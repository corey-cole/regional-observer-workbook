"""Workbook form alignment with ORB / half-scale BRISK, precomputed features,
multi-stage phone-camera registration, and local table grid-line snapping.

Works with both portrait (e.g. PS-3, PS-4) and landscape (e.g. PS-2) form
templates and shares the canonical `<page>.features.json` schema packaged in
`regional_observer_workbook.assets`:
  - `orb`   : full-scale (1.0x) ORB, 1,500 keypoints, 32-byte descriptors,
              BFMatcher(NORM_HAMMING) top 20% + RANSAC(3.0)
  - `brisk` : half-scale (0.5x) BRISK, top 2,000 keypoints by response, 64-byte
              descriptors, BFMatcher(NORM_HAMMING, crossCheck=True) + RANSAC(3.0),
              rescaled back to full template coordinates before warpPerspective

Phone-camera registration pipeline (`mode="camera"` or `"auto"` fallback):
  0. Optional lens undistortion (`CameraCalibration` JSON profile)
  1. Multi-cue 4-corner document quad detection & orientation-matched coarse warp
  2. Morphological shadow flattening + gentle CLAHE for uniform keypoint detection
  3. 4x4 spatially-bucketed BRISK/ORB Pass-1 alignment (auto 0/90/180/270 check)
     + Pass-2 fine homography refinement + single composed full-res `warpPerspective`
  4. Optional local table grid-line snapping (`snap_grid`) for curled/clipped pages
"""

from __future__ import annotations

import base64
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import numpy.typing as npt

from .camera_calibration import CameraCalibration, undistort_image
from .consts import FormName, Revision
from .form_original import list_pages
from .form_original import load as load_form_original
from .form_original import load_features as load_packaged_features
from .operations import (
    compute_inlier_ratio,
    image_as_grayscale,
    image_validator,
    is_homography_plausible,
    scale_consistency,
    y_coordinate_correlation,
)

LOGGER = logging.getLogger(__name__)

ORB_MAX_FEATURES = 1500
BRISK_MAX_FEATURES = 2000
BRISK_SCALE = 0.5
BRISK_DEFAULT_PARAMS: dict[str, float | int] = {
    "thresh": 30,
    "octaves": 3,
    "patternScale": 1.0,
}

SUPPORTED_ALGORITHMS = ("orb", "brisk")
SUPPORTED_MODES = ("scanner", "camera", "auto")


@dataclass(frozen=True)
class TemplateFeatures:
    """Precomputed or runtime-extracted template keypoints and binary descriptors."""

    algorithm: str
    scale: float
    max_features: int
    width: int
    height: int
    points: npt.NDArray[np.float32]  # shape (N, 2) in full-resolution template coords
    descriptors: npt.NDArray[np.uint8]  # shape (N, D)
    brisk_params: dict[str, float | int] | None = None
    precomputed: bool = False

    @property
    def count(self) -> int:
        return int(self.points.shape[0])

    @property
    def desc_cols(self) -> int:
        return int(self.descriptors.shape[1])


@dataclass(frozen=True)
class TemplateFeatureBundle:
    """Collection of template features keyed by alignment algorithm."""

    revision: str
    form: str
    width: int
    height: int
    generator: str
    algorithms: dict[str, TemplateFeatures]
    page: str = "page1"


@dataclass(frozen=True)
class AlignmentResult:
    """Aligned grayscale page, homography matrix, and registration diagnostics."""

    aligned_gray: npt.NDArray[np.uint8]
    homography: npt.NDArray[np.float64]
    diagnostics: dict[str, Any]


# ---------------------------------------------------------------------------
# Feature Extraction & Precomputed Template Loading
# ---------------------------------------------------------------------------


def extract_features(
    gray: npt.NDArray[np.uint8],
    algorithm: str = "orb",
    *,
    scale: float | None = None,
    max_features: int | None = None,
    brisk_params: dict[str, float | int] | None = None,
    spatial_grid: tuple[int, int] | None = None,
    max_per_cell: int | None = None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint8], int]:
    """Extract keypoints (in full-resolution coordinates) and descriptors from grayscale image.

    When `spatial_grid=(rows, cols)` is provided (used by the camera pipeline), keypoints
    are capped per spatial bucket so dense handwriting in a table cannot starve printed
    header/footer regions of registration keypoints.
    """
    algo = algorithm.lower().strip()
    if algo not in SUPPORTED_ALGORITHMS:
        raise ValueError(
            f"Unsupported alignment algorithm {algorithm!r}; expected one of {SUPPORTED_ALGORITHMS}"
        )

    full_h, full_w = gray.shape[:2]
    eff_scale = (BRISK_SCALE if algo == "brisk" else 1.0) if scale is None else float(scale)

    if eff_scale != 1.0:
        scaled_w = max(16, int(round(full_w * eff_scale)))
        scaled_h = max(16, int(round(full_h * eff_scale)))
        sx = scaled_w / full_w
        sy = scaled_h / full_h
        working = cv2.resize(gray, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
    else:
        sx = 1.0
        sy = 1.0
        working = gray

    wh, ww = working.shape[:2]

    if algo == "brisk":
        if not hasattr(cv2, "BRISK_create"):
            raise RuntimeError(
                f"cv2.BRISK_create is unavailable in OpenCV {cv2.__version__}. "
                "Install OpenCV 4.x (`opencv-python-headless>=4.12.0.88,<5`)."
            )
        params = {**BRISK_DEFAULT_PARAMS, **(brisk_params or {})}
        cap = BRISK_MAX_FEATURES if max_features is None else int(max_features)
        brisk = cv2.BRISK_create(
            int(params["thresh"]),
            int(params["octaves"]),
            float(params["patternScale"]),
        )
        all_kps = brisk.detect(working, None)
        detected_count = len(all_kps)
        if detected_count == 0:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 64), dtype=np.uint8), 0

        if spatial_grid is not None:
            g_rows, g_cols = spatial_grid
            cell_cap = (
                int(max_per_cell)
                if max_per_cell is not None
                else max(50, int(math.ceil(cap / max(1, g_rows * g_cols))))
            )
            buckets: list[list[list[cv2.KeyPoint]]] = [
                [[] for _ in range(g_cols)] for _ in range(g_rows)
            ]
            for kp in all_kps:
                bc = min(g_cols - 1, max(0, int(kp.pt[0] / max(1, ww) * g_cols)))
                br = min(g_rows - 1, max(0, int(kp.pt[1] / max(1, wh) * g_rows)))
                buckets[br][bc].append(kp)
            top_kps: list[cv2.KeyPoint] = []
            for row_b in buckets:
                for b in row_b:
                    if b:
                        b.sort(key=lambda kp: kp.response, reverse=True)
                        top_kps.extend(b[:cell_cap])
        else:
            top_kps = sorted(all_kps, key=lambda kp: kp.response, reverse=True)[:cap]

        kept_kps, descriptors = brisk.compute(working, top_kps)
        if descriptors is None or len(kept_kps) == 0:
            return (
                np.empty((0, 2), dtype=np.float32),
                np.empty((0, 64), dtype=np.uint8),
                detected_count,
            )

        points = np.array(
            [[kp.pt[0] / sx, kp.pt[1] / sy] for kp in kept_kps],
            dtype=np.float32,
        )
        return points, np.ascontiguousarray(descriptors, dtype=np.uint8), detected_count

    cap = ORB_MAX_FEATURES if max_features is None else int(max_features)
    orb = cv2.ORB_create(cap)
    kps, descriptors = orb.detectAndCompute(working, None)
    if descriptors is None or len(kps) == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 32), dtype=np.uint8), 0

    points = np.array(
        [[kp.pt[0] / sx, kp.pt[1] / sy] for kp in kps],
        dtype=np.float32,
    )
    return points, np.ascontiguousarray(descriptors, dtype=np.uint8), len(kps)


def build_template_features(
    template_gray: npt.NDArray[np.uint8] | None = None,
    algorithms: Sequence[str] = SUPPORTED_ALGORITHMS,
    *,
    revision: Revision = Revision.v2018,
    form_name: FormName = FormName.PS4,
    page: str = "page1",
    max_features: int | None = None,
) -> TemplateFeatureBundle:
    """Compute template keypoints and descriptors for the requested alignment algorithms."""
    if template_gray is None:
        template_gray = load_form_original(revision=revision, form_name=form_name, page=page)
    gray = image_as_grayscale(template_gray)
    if gray is None:
        raise ValueError("Template image could not be converted to grayscale")
    image_validator(gray, "original")
    height, width = int(gray.shape[0]), int(gray.shape[1])

    entries: dict[str, TemplateFeatures] = {}
    for algo in algorithms:
        algo_l = algo.lower().strip()
        if algo_l == "brisk":
            cap = BRISK_MAX_FEATURES if max_features is None else int(max_features)
            pts, desc, _ = extract_features(
                gray,
                "brisk",
                scale=BRISK_SCALE,
                max_features=cap,
                brisk_params=BRISK_DEFAULT_PARAMS,
            )
            entries["brisk"] = TemplateFeatures(
                algorithm="brisk",
                scale=BRISK_SCALE,
                max_features=cap,
                width=width,
                height=height,
                points=pts,
                descriptors=desc,
                brisk_params=dict(BRISK_DEFAULT_PARAMS),
                precomputed=False,
            )
        elif algo_l == "orb":
            cap = ORB_MAX_FEATURES if max_features is None else int(max_features)
            pts, desc, _ = extract_features(
                gray,
                "orb",
                scale=1.0,
                max_features=cap,
            )
            entries["orb"] = TemplateFeatures(
                algorithm="orb",
                scale=1.0,
                max_features=cap,
                width=width,
                height=height,
                points=pts,
                descriptors=desc,
                brisk_params=None,
                precomputed=False,
            )
        else:
            raise ValueError(f"Unsupported alignment algorithm {algo!r}")

    return TemplateFeatureBundle(
        revision=revision.value,
        form=form_name.value,
        page=page,
        width=width,
        height=height,
        generator=f"opencv-python@{cv2.__version__}",
        algorithms=entries,
    )


def save_template_features(bundle: TemplateFeatureBundle, path: Path) -> Path:
    """Serialize `TemplateFeatureBundle` to JSON using the canonical `<page>.features.json` schema."""
    algos_payload: dict[str, dict[str, Any]] = {}
    for name, entry in bundle.algorithms.items():
        pts_le = np.ascontiguousarray(entry.points, dtype="<f4")
        desc_u8 = np.ascontiguousarray(entry.descriptors, dtype=np.uint8)
        item: dict[str, Any] = {
            "algorithm": entry.algorithm,
            "scale": float(entry.scale),
            "maxFeatures": int(entry.max_features),
            "count": int(entry.count),
            "descRows": int(desc_u8.shape[0]),
            "descCols": int(desc_u8.shape[1]),
            "descType": 0,  # CV_8UC1
            "pointsB64": base64.b64encode(pts_le.tobytes()).decode("ascii"),
            "descriptorsB64": base64.b64encode(desc_u8.tobytes()).decode("ascii"),
        }
        if entry.brisk_params is not None:
            item["briskParams"] = dict(entry.brisk_params)
        algos_payload[name] = item

    payload = {
        "schemaVersion": 2,
        "revision": bundle.revision,
        "form": bundle.form,
        "page": bundle.page,
        "width": int(bundle.width),
        "height": int(bundle.height),
        "generator": bundle.generator,
        "algorithms": algos_payload,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return path


def parse_template_features(payload: dict[str, Any]) -> TemplateFeatureBundle:
    """Decode a `<page>.features.json` dictionary into a `TemplateFeatureBundle`."""
    width = int(payload["width"])
    height = int(payload["height"])
    entries: dict[str, TemplateFeatures] = {}

    for name, item in payload.get("algorithms", {}).items():
        count = int(item["count"])
        desc_rows = int(item["descRows"])
        desc_cols = int(item["descCols"])
        pts_raw = base64.b64decode(item["pointsB64"])
        desc_raw = base64.b64decode(item["descriptorsB64"])
        points = (
            np.frombuffer(pts_raw, dtype="<f4").reshape(count, 2).astype(np.float32, copy=True)
        )
        descriptors = (
            np.frombuffer(desc_raw, dtype=np.uint8).reshape(desc_rows, desc_cols).copy()
        )
        entries[name] = TemplateFeatures(
            algorithm=str(item.get("algorithm", name)),
            scale=float(item.get("scale", 1.0)),
            max_features=int(item.get("maxFeatures", count)),
            width=width,
            height=height,
            points=points,
            descriptors=descriptors,
            brisk_params=item.get("briskParams"),
            precomputed=True,
        )

    return TemplateFeatureBundle(
        revision=str(payload.get("revision", Revision.v2018.value)),
        form=str(payload.get("form", FormName.PS4.value)),
        page=str(payload.get("page", "page1")),
        width=width,
        height=height,
        generator=str(payload.get("generator", "precomputed")),
        algorithms=entries,
    )


def load_template_features(
    revision: Revision,
    form_name: FormName,
    page: str = "page1",
) -> TemplateFeatureBundle:
    """Load packaged precomputed template features (`<page>.features.json`) for a form."""
    payload = load_packaged_features(revision=revision, form_name=form_name, page=page)
    return parse_template_features(payload)


def load_template_features_from_file(path: Path) -> TemplateFeatureBundle:
    """Load precomputed template keypoints and descriptors from an external JSON file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return parse_template_features(payload)


# ---------------------------------------------------------------------------
# Feature Matching Core (Shared by Scanner & Camera Modes)
# ---------------------------------------------------------------------------


def _match_and_find_homography(
    working_gray: npt.NDArray[np.uint8],
    template_entry: TemplateFeatures,
    *,
    keep_percent: float = 0.2,
    ransac_thresh: float = 3.0,
    max_iters: int = 2000,
    confidence: float = 0.995,
    spatial_grid: tuple[int, int] | None = None,
    max_per_cell: int | None = None,
) -> tuple[npt.NDArray[np.float64], dict[str, Any]]:
    """Match features of `working_gray` against `template_entry` and estimate RANSAC homography."""
    algorithm = template_entry.algorithm
    scan_pts, scan_desc, detected_kps = extract_features(
        working_gray,
        algorithm=algorithm,
        scale=template_entry.scale,
        max_features=template_entry.max_features,
        brisk_params=template_entry.brisk_params,
        spatial_grid=spatial_grid,
        max_per_cell=max_per_cell,
    )
    if scan_desc.size == 0 or len(scan_pts) < 4:
        raise ValueError(f"No {algorithm.upper()} features detected in image")

    use_cross_check = algorithm == "brisk"
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=use_cross_check)
    matches = matcher.match(scan_desc, template_entry.descriptors)
    total_matches = len(matches)
    if total_matches == 0:
        raise ValueError("No matches found between scan and template")

    matches = sorted(matches, key=lambda m: m.distance)
    keep = total_matches if use_cross_check else int(total_matches * keep_percent)
    max_q = len(scan_pts)
    max_t = template_entry.count
    filtered = [
        m for m in matches[:keep] if 0 <= m.queryIdx < max_q and 0 <= m.trainIdx < max_t
    ]
    if len(filtered) < 4:
        raise ValueError("Not enough valid feature matches to compute homography")

    src_pts = np.array([scan_pts[m.queryIdx] for m in filtered], dtype=np.float32)
    dst_pts = np.array([template_entry.points[m.trainIdx] for m in filtered], dtype=np.float32)

    scale_ratio = float(scale_consistency(src_pts, dst_pts))
    y_corr = float(y_coordinate_correlation(src_pts, dst_pts))
    warnings_list: list[str] = []
    if scale_ratio < 0.8 or scale_ratio > 1.2:
        warnings_list.append(f"Significant scale discrepancy ({scale_ratio:.2f})")
    if y_corr < 0.5:
        warnings_list.append(f"Low Y-coordinate correlation ({y_corr:.2f})")

    H, mask = cv2.findHomography(
        src_pts,
        dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_thresh,
        maxIters=max_iters,
        confidence=confidence,
    )
    if H is None or mask is None:
        raise ValueError("No homography found between scan and template")

    inlier_ratio = float(compute_inlier_ratio(mask, src_pts))
    inliers = int(np.sum(mask.ravel() != 0))
    if inlier_ratio < 0.2:
        warnings_list.append(f"Low inlier ratio ({inlier_ratio:.1%})")

    dst_size = (template_entry.width, template_entry.height)
    if not is_homography_plausible(H, working_gray.shape, dst_size):
        raise ValueError("Homography is geometrically nonsensical")

    match_strategy = (
        "cross_check" if use_cross_check else f"top_{int(round(keep_percent * 100))}pct"
    )
    diag: dict[str, Any] = {
        "algorithm": algorithm,
        "scale": template_entry.scale,
        "template_precomputed": template_entry.precomputed,
        "match_strategy": match_strategy,
        "scan_detected_keypoints": detected_kps,
        "scan_keypoints": int(len(scan_pts)),
        "template_keypoints": template_entry.count,
        "total_matches": total_matches,
        "kept_matches": len(filtered),
        "inliers": inliers,
        "inlier_ratio": inlier_ratio,
        "scale_ratio": scale_ratio,
        "y_corr": y_corr,
        "warnings": warnings_list,
    }
    return H, diag


def align_scan(
    scan: npt.NDArray[np.uint8],
    template_entry: TemplateFeatures,
    *,
    keep_percent: float = 0.2,
) -> AlignmentResult:
    """Align a flatbed document scan to precomputed template features."""
    image_validator(scan, "scan")
    if not (0.0 < keep_percent <= 1.0):
        raise ValueError("keep_percent must be in (0, 1]")

    scan_gray = image_as_grayscale(scan)
    if scan_gray is None:
        raise ValueError("Scanned image could not be converted to grayscale")

    orig_w, orig_h = template_entry.width, template_entry.height
    scan_h, scan_w = int(scan_gray.shape[0]), int(scan_gray.shape[1])

    scale_factor = orig_w / scan_w
    downscaled = scale_factor <= 0.5
    if downscaled:
        LOGGER.info("Resizing scan by %.2f to match template dimensions", scale_factor)
        working = cv2.resize(scan_gray, (orig_w, orig_h))
    else:
        working = scan_gray

    H, diag = _match_and_find_homography(working, template_entry, keep_percent=keep_percent)
    for w_msg in diag["warnings"]:
        LOGGER.warning("%s", w_msg)

    aligned = cv2.warpPerspective(working, H, (orig_w, orig_h))
    diag.update(
        {
            "mode": "scanner",
            "scan_width": scan_w,
            "scan_height": scan_h,
            "downscaled": downscaled,
        }
    )

    LOGGER.info(
        "Aligned scan with %s (scale=%.1fx, precomputed=%s, %s): %d/%d inliers (%.1f%%)",
        diag["algorithm"].upper(),
        diag["scale"],
        diag["template_precomputed"],
        diag["match_strategy"],
        diag["inliers"],
        diag["kept_matches"],
        diag["inlier_ratio"] * 100.0,
    )
    return AlignmentResult(aligned_gray=aligned, homography=H, diagnostics=diag)


def align_to_best_page(
    scan: npt.NDArray[np.uint8],
    revision: Revision,
    form_name: FormName,
    *,
    algorithm: str = "brisk",
    pages: Sequence[str] | None = None,
) -> tuple[str, AlignmentResult]:
    """Align an upright flatbed scan to whichever printing of a form it matches best.

    Some editions were printed more than once with the columns in different places (see
    `list_pages`). This aligns the scan to each one and keeps the one with the most RANSAC
    inliers. Load the bounding boxes for the page it returns, not for `page1`.

    A scan wider than the template is shrunk to the template's width first, which matters for
    the 200 dpi scans that archives hold. As in `align_scan`, the homography is then from
    the shrunken scan.

    The inliers for every page tried are in `diagnostics["page_inliers"]`. There is always a
    best page, even for a scan of another form, so check `diagnostics["inliers"]` too.
    """
    image_validator(scan, "scan")
    names = list(pages) if pages is not None else list_pages(revision, form_name)
    if not names:
        raise ValueError(f"No pages packaged for {revision.value}/{form_name.value}")
    gray = image_as_grayscale(scan)
    if gray is None:
        raise ValueError("Scanned image could not be converted to grayscale")

    found: dict[str, AlignmentResult] = {}
    for name in names:
        entry = load_template_features(revision, form_name, page=name).algorithms[algorithm]
        working = gray
        if gray.shape[1] > entry.width:
            height = round(gray.shape[0] * entry.width / gray.shape[1])
            working = cv2.resize(gray, (entry.width, height), interpolation=cv2.INTER_AREA)
        try:
            found[name] = align_scan(working, entry)
        except ValueError as err:
            LOGGER.info("Could not align to %s: %s", name, err)
    if not found:
        raise ValueError(
            f"Scan could not be aligned to any page of {revision.value}/{form_name.value}"
        )

    best = max(found, key=lambda name: found[name].diagnostics["inliers"])
    found[best].diagnostics.update(
        page=best,
        page_inliers={
            name: found[name].diagnostics["inliers"] if name in found else 0 for name in names
        },
    )
    return best, found[best]


# ---------------------------------------------------------------------------
# Phone-Photo Registration Pipeline (Stages 0 - 4)
# ---------------------------------------------------------------------------


def flatten_shadows(gray: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Normalize uneven camera shadows by dividing out a smooth morphological background.

    Preserves dark ink strokes and leaves uniformly lit flatbed scans virtually unchanged.
    """
    h, w = gray.shape[:2]
    small_w = max(64, w // 4)
    small_h = max(64, h // 4)
    small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)

    # Closing with a large kernel lifts dark handwriting & table lines out of the background model
    ksize = max(9, (min(small_w, small_h) // 25) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=max(5.0, ksize * 0.6))
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    flat = (gray.astype(np.float32) / np.maximum(bg, 12.0)) * 255.0
    return np.clip(flat, 0, 255).astype(np.uint8)


def _enhance_for_features(flat_gray: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Apply gentle local contrast enhancement strictly for keypoint detection."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(flat_gray)


def _order_quad_corners(pts: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Order 4 quad points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]  # TL
    ordered[2] = pts[np.argmax(s)]  # BR
    ordered[1] = pts[np.argmin(d)]  # TR
    ordered[3] = pts[np.argmax(d)]  # BL
    return ordered


def _quad_corner_angles_deg(quad: npt.NDArray[np.float32]) -> list[float]:
    angles = []
    for i in range(4):
        p_prev = quad[(i - 1) % 4]
        p_curr = quad[i]
        p_next = quad[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom < 1e-6:
            return [0.0, 0.0, 0.0, 0.0]
        cos_a = max(-1.0, min(1.0, float(np.dot(v1, v2) / denom)))
        angles.append(math.degrees(math.acos(cos_a)))
    return angles


def detect_document_quad(
    gray: npt.NDArray[np.uint8],
    *,
    target_landscape: bool = False,
    max_detect_dim: int = 1200,
) -> tuple[npt.NDArray[np.float32] | None, dict[str, Any]]:
    """Detect the 4 corners of a paper form sheet in a phone photo.

    Uses three complementary cues (Otsu bright-sheet mask, adaptive luminance mask,
    and Canny edge contours) and scores candidates by area, interior/exterior
    brightness contrast, convexity, corner angle regularity, and paper aspect ratio.

    Returns `(quad_full_res, info)` where `quad_full_res` is shape `(4, 2)` float32
    ordered `[TL, TR, BR, BL]` oriented to match `target_landscape` (portrait when
    `False`, landscape when `True`), or `None` when no visible page borders exist.
    """
    h, w = gray.shape[:2]
    scale = min(1.0, max_detect_dim / float(max(h, w)))
    if scale < 1.0:
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sw, sh = w, h
        small = gray

    img_area = float(sw * sh)
    blurred = cv2.GaussianBlur(small, (11, 11), 0)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    closed = cv2.morphologyEx(blurred, cv2.MORPH_CLOSE, close_k)

    # Cue 1: Otsu bright paper mask (ideal for white paper on darker desks)
    _, mask_otsu = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask_otsu = cv2.morphologyEx(mask_otsu, cv2.MORPH_CLOSE, close_k)

    # Cue 2: Bright-percentile paper mask (handles uneven indoor shadows)
    p70 = float(np.percentile(closed, 70))
    mean_v = float(np.mean(closed))
    thresh_lum = max(50.0, min(p70 - 10.0, mean_v + 0.15 * float(np.std(closed))))
    _, mask_lum = cv2.threshold(closed, thresh_lum, 255, cv2.THRESH_BINARY)
    mask_lum = cv2.morphologyEx(mask_lum, cv2.MORPH_CLOSE, close_k)

    # Cue 3: Canny edges after smoothing/closing (handles light-colored desks)
    edges = cv2.Canny(closed, 35, 110)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)

    best_quad: npt.NDArray[np.float32] | None = None
    best_score = -1.0
    best_cue = "none"
    best_area_frac = 0.0

    for cue_name, binary in (("otsu", mask_otsu), ("luminance", mask_lum), ("canny", edges)):
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

        for cnt in contours:
            hull = cv2.convexHull(cnt)
            peri = cv2.arcLength(hull, True)
            if peri < 100.0:
                continue

            quad_cand = None
            for eps_frac in (0.015, 0.02, 0.03, 0.04, 0.055):
                approx = cv2.approxPolyDP(hull, eps_frac * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad_cand = approx.reshape(4, 2).astype(np.float32)
                    break
            if quad_cand is None:
                continue

            area = float(cv2.contourArea(quad_cand))
            area_frac = area / img_area
            # Reject tiny sub-boxes (<14%) and full-frame image borders (>96.5%)
            if area_frac < 0.14 or area_frac > 0.965:
                continue

            ordered = _order_quad_corners(quad_cand)
            angles = _quad_corner_angles_deg(ordered)
            if min(angles) < 40.0 or max(angles) > 140.0:
                continue

            top_w = float(np.linalg.norm(ordered[1] - ordered[0]))
            bot_w = float(np.linalg.norm(ordered[2] - ordered[3]))
            left_h = float(np.linalg.norm(ordered[3] - ordered[0]))
            right_h = float(np.linalg.norm(ordered[2] - ordered[1]))
            avg_w = 0.5 * (top_w + bot_w)
            avg_h = 0.5 * (left_h + right_h)
            if avg_w < 50.0 or avg_h < 50.0:
                continue

            aspect = min(avg_w, avg_h) / max(avg_w, avg_h)
            # A4 = 0.707, US Letter = 0.773; allow perspective foreshortening 0.45..0.92
            if aspect < 0.45 or aspect > 0.92:
                continue

            # White sheet should be brighter inside than the surrounding background
            poly_mask = np.zeros((sh, sw), dtype=np.uint8)
            cv2.fillConvexPoly(poly_mask, ordered.astype(np.int32), 255)
            inside_mean = float(cv2.mean(small, mask=poly_mask)[0])
            outside_mean = float(cv2.mean(small, mask=cv2.bitwise_not(poly_mask))[0])
            contrast = max(0.0, (inside_mean - outside_mean) / 255.0)
            if cue_name in ("otsu", "luminance") and inside_mean < outside_mean + 8.0:
                continue

            angle_err = sum(abs(a - 90.0) for a in angles) / (4.0 * 50.0)
            angle_score = max(0.0, 1.0 - angle_err)
            aspect_score = max(0.0, 1.0 - abs(aspect - 0.707) / 0.35)
            score = (
                0.45 * area_frac
                + 0.30 * contrast
                + 0.15 * angle_score
                + 0.10 * aspect_score
            )

            if score > best_score:
                best_score = score
                best_quad = ordered
                best_cue = cue_name
                best_area_frac = area_frac

    if best_quad is None:
        return None, {
            "quad_detected": False,
            "quad_cue": "none",
            "quad_area_frac": 0.0,
            "quad_landscape_rotated": False,
        }

    # Rescale corners to full resolution
    quad_full = best_quad.copy()
    quad_full[:, 0] /= sw / float(w)
    quad_full[:, 1] /= sh / float(h)

    # Rotate corner mapping 90 deg CW if the detected sheet's orientation differs
    # from the target template orientation (portrait vs landscape).
    avg_w = 0.5 * (
        float(np.linalg.norm(quad_full[1] - quad_full[0]))
        + float(np.linalg.norm(quad_full[2] - quad_full[3]))
    )
    avg_h = 0.5 * (
        float(np.linalg.norm(quad_full[3] - quad_full[0]))
        + float(np.linalg.norm(quad_full[2] - quad_full[1]))
    )
    quad_is_landscape = avg_w > avg_h
    rotated_orientation = quad_is_landscape != target_landscape
    if rotated_orientation:
        # Map [BL, TL, TR, BR] -> [TL, TR, BR, BL] (90 deg clockwise)
        quad_full = np.array(
            [quad_full[3], quad_full[0], quad_full[1], quad_full[2]], dtype=np.float32
        )

    return quad_full, {
        "quad_detected": True,
        "quad_cue": best_cue,
        "quad_area_frac": round(best_area_frac, 3),
        "quad_score": round(best_score, 3),
        "quad_landscape_rotated": rotated_orientation,
        "quad_corners": quad_full.round(1).tolist(),
    }


def _rotation_matrix_90(w: int, h: int, k_cw: int) -> tuple[npt.NDArray[np.float64], int, int]:
    """Return 3x3 homogeneous matrix rotating a `(w, h)` image by `k_cw * 90` degrees CW."""
    k = k_cw % 4
    if k == 0:
        return np.eye(3, dtype=np.float64), w, h
    if k == 1:  # 90 deg CW: (x, y) -> (h - 1 - y, x)
        M = np.array(
            [[0.0, -1.0, float(h - 1)], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        return M, h, w
    if k == 2:  # 180 deg: (x, y) -> (w - 1 - x, h - 1 - y)
        M = np.array(
            [[-1.0, 0.0, float(w - 1)], [0.0, -1.0, float(h - 1)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return M, w, h
    # 270 deg CW (90 CCW): (x, y) -> (y, w - 1 - x)
    M = np.array(
        [[0.0, 1.0, 0.0], [-1.0, 0.0, float(w - 1)], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    return M, h, w


def _rotate_image_cw(img: npt.NDArray[np.uint8], k_cw: int) -> npt.NDArray[np.uint8]:
    k = k_cw % 4
    if k == 0:
        return img
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


def _best_oriented_homography(
    coarse_feat_gray: npt.NDArray[np.uint8],
    template_entry: TemplateFeatures,
    rotations_cw: Sequence[int],
    *,
    keep_percent: float = 0.2,
    ransac_thresh: float = 5.0,
    spatial_grid: tuple[int, int] | None = (4, 4),
    max_per_cell: int = 300,
) -> tuple[npt.NDArray[np.float64], int, dict[str, Any]]:
    """Try candidate 90-deg rotations (fast-pathing 0 deg when confident) and return best match."""
    h, w = coarse_feat_gray.shape[:2]
    best_H = None
    best_k = 0
    best_diag: dict[str, Any] | None = None
    last_err: Exception | None = None

    for k in rotations_cw:
        rot_img = _rotate_image_cw(coarse_feat_gray, k)
        try:
            H_rot, diag = _match_and_find_homography(
                rot_img,
                template_entry,
                keep_percent=keep_percent,
                ransac_thresh=ransac_thresh,
                max_iters=5000,
                confidence=0.999,
                spatial_grid=spatial_grid,
                max_per_cell=max_per_cell,
            )
            R_mat, _, _ = _rotation_matrix_90(w, h, k)
            H_combined = H_rot @ R_mat

            if best_diag is None or diag["inliers"] > best_diag["inliers"]:
                best_H = H_combined
                best_k = k
                best_diag = diag

            # Early exit on upright pass when alignment is already strong
            if k == 0 and diag["inliers"] >= 70:
                break
        except ValueError as err:
            last_err = err
            continue

    if best_H is None or best_diag is None:
        raise ValueError(
            f"Camera alignment failed across rotations {list(rotations_cw)}: {last_err}"
        )

    return best_H, best_k, best_diag


def align_camera_scan(
    photo: npt.NDArray[np.uint8],
    template_entry: TemplateFeatures,
    *,
    calibration: CameraCalibration | None = None,
    keep_percent: float = 0.2,
    debug_dir: Path | None = None,
) -> AlignmentResult:
    """Multi-stage phone-photo registration pipeline for workbook forms.

    Stages:
      0. Optional camera lens undistortion (`CameraCalibration`)
      1. Orientation-aware page-quad detection & coarse perspective rectification
      2. Morphological shadow flattening + gentle CLAHE for feature matching
      3. 4x4 spatially-bucketed BRISK/ORB Pass-1 alignment (0/90/180/270 check)
         + Pass-2 fine refinement
      4. Single composed full-resolution `warpPerspective` + clean shadow flattening
    """
    image_validator(photo, "scan")
    if not (0.0 < keep_percent <= 1.0):
        raise ValueError("keep_percent must be in (0, 1]")

    gray_raw = image_as_grayscale(photo)
    if gray_raw is None:
        raise ValueError("Photo could not be converted to grayscale")

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    # Stage 0: Optional camera lens undistortion
    undistorted = False
    if calibration is not None:
        gray_src = undistort_image(gray_raw, calibration, alpha=0.0)
        undistorted = True
    else:
        gray_src = gray_raw

    src_h, src_w = int(gray_src.shape[0]), int(gray_src.shape[1])
    orig_w, orig_h = template_entry.width, template_entry.height
    target_landscape = orig_w > orig_h

    # Stage 1: Document quad detection & coarse rectification
    quad_full, quad_info = detect_document_quad(gray_src, target_landscape=target_landscape)

    if quad_full is not None:
        dst_quad = np.array(
            [[0, 0], [orig_w - 1, 0], [orig_w - 1, orig_h - 1], [0, orig_h - 1]],
            dtype=np.float32,
        )
        H_coarse = cv2.getPerspectiveTransform(quad_full, dst_quad).astype(np.float64)
        coarse_gray = cv2.warpPerspective(gray_src, H_coarse, (orig_w, orig_h))
        # Quad already oriented to match template aspect; check upright vs 180 deg
        rotations_to_try: Sequence[int] = (0, 2)

        if debug_dir is not None:
            vis = cv2.cvtColor(gray_src, cv2.COLOR_GRAY2BGR)
            cv2.polylines(
                vis, [quad_full.astype(np.int32)], True, (0, 200, 0), max(3, src_w // 400)
            )
            cv2.imwrite(str(debug_dir / "01_detected_quad.png"), vis)
            cv2.imwrite(str(debug_dir / "02_coarse_rectified.png"), coarse_gray)
    else:
        # Tightly cropped photo without 4 visible borders: aspect-preserving downscale only
        max_dim = max(src_w, src_h)
        target_long = float(max(orig_w, orig_h))
        if max_dim > int(target_long * 1.1):
            s = target_long / float(max_dim)
            cw, ch = max(64, int(round(src_w * s))), max(64, int(round(src_h * s)))
            sx, sy = cw / float(src_w), ch / float(src_h)
            H_coarse = np.array(
                [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
            )
            coarse_gray = cv2.resize(gray_src, (cw, ch), interpolation=cv2.INTER_AREA)
        else:
            H_coarse = np.eye(3, dtype=np.float64)
            coarse_gray = gray_src
        same_orient = (src_w > src_h) == target_landscape
        rotations_to_try = (0, 2, 1, 3) if same_orient else (1, 3, 0, 2)

    # Stage 2: Illumination normalization for feature detection
    coarse_flat = flatten_shadows(coarse_gray)
    coarse_feat = _enhance_for_features(coarse_flat)
    if debug_dir is not None:
        cv2.imwrite(str(debug_dir / "03_illum_norm_features.png"), coarse_feat)

    # Stage 3A: Precomputed BRISK/ORB Pass-1 alignment (spatially bucketed keypoints so
    # dense handwriting cannot starve printed header/footer features)
    H_fine1, rot_k, fine_diag = _best_oriented_homography(
        coarse_feat,
        template_entry,
        rotations_to_try,
        keep_percent=keep_percent,
        ransac_thresh=5.0,
        spatial_grid=(4, 4),
        max_per_cell=300,
    )
    H_total = H_fine1 @ H_coarse
    if not is_homography_plausible(H_total, gray_src.shape, (orig_w, orig_h)):
        raise ValueError("Composed Pass-1 camera homography is geometrically nonsensical")

    # Stage 3B: Pass-2 fine homography refinement directly on the Pass-1 aligned frame
    # (removes any residual scale/margin offset from loose spiral-notebook quads)
    pass1_inliers = int(fine_diag["inliers"])
    refined = False
    pass1_gray = cv2.warpPerspective(gray_src, H_total, (orig_w, orig_h))
    pass1_feat = _enhance_for_features(flatten_shadows(pass1_gray))
    try:
        H_fine2, refine_diag = _match_and_find_homography(
            pass1_feat,
            template_entry,
            keep_percent=keep_percent,
            ransac_thresh=3.0,
            max_iters=5000,
            confidence=0.999,
            spatial_grid=(4, 4),
            max_per_cell=300,
        )
        H_candidate = H_fine2 @ H_total
        if refine_diag["inliers"] >= max(pass1_inliers, 40) and is_homography_plausible(
            H_candidate, gray_src.shape, (orig_w, orig_h)
        ):
            H_total = H_candidate
            fine_diag = refine_diag
            refined = True
    except ValueError:
        pass

    # Single composed warp directly from the full-resolution source image (no double blur)
    aligned_raw = (
        cv2.warpPerspective(gray_src, H_total, (orig_w, orig_h)) if refined else pass1_gray
    )
    aligned_clean = flatten_shadows(aligned_raw)

    if debug_dir is not None:
        cv2.imwrite(str(debug_dir / "04_aligned_final.png"), aligned_clean)

    diag: dict[str, Any] = {
        **fine_diag,
        **quad_info,
        "mode": "camera",
        "undistorted": undistorted,
        "camera_model": calibration.camera_model if calibration else None,
        "scan_width": src_w,
        "scan_height": src_h,
        "fine_rotation_deg": (rot_k % 4) * 90,
        "pass1_inliers": pass1_inliers,
        "pass2_refined": refined,
    }
    LOGGER.info(
        "Camera-aligned (%s, quad=%s[%s], rot=%d deg, undistort=%s): %d/%d inliers (%.1f%%)",
        diag["algorithm"].upper(),
        diag["quad_detected"],
        diag["quad_cue"],
        diag["fine_rotation_deg"],
        undistorted,
        diag["inliers"],
        diag["kept_matches"],
        diag["inlier_ratio"] * 100.0,
    )
    return AlignmentResult(aligned_gray=aligned_clean, homography=H_total, diagnostics=diag)


# ---------------------------------------------------------------------------
# Stage 4: Local Table Grid-Line Snapping (Handles Non-Planar Page Curl)
# ---------------------------------------------------------------------------


def _snap_1d_lines(
    projection: npt.NDArray[np.float64],
    expected_coords: Sequence[int],
    *,
    max_shift: int = 12,
    min_peak_ratio: float = 0.25,
) -> tuple[list[int], int]:
    """Snap a monotonic sequence of 1D grid-line coordinates to local projection peaks."""
    n = len(expected_coords)
    proj_len = len(projection)
    global_peak = float(np.max(projection)) if proj_len > 0 else 0.0
    if global_peak <= 0.0 or n < 2:
        return [int(c) for c in expected_coords], 0

    raw_offsets: list[float | None] = []
    detected = 0
    for c in expected_coords:
        lo = max(0, int(c) - max_shift)
        hi = min(proj_len, int(c) + max_shift + 1)
        if hi <= lo:
            raw_offsets.append(None)
            continue
        window = projection[lo:hi]
        peak_idx = int(np.argmax(window))
        peak_val = float(window[peak_idx])
        if peak_val >= global_peak * min_peak_ratio:
            raw_offsets.append(float((lo + peak_idx) - int(c)))
            detected += 1
        else:
            raw_offsets.append(None)

    min_required = min(n, max(2, n // 3) if n <= 4 else max(3, n // 3))
    if detected < min_required:
        return [int(c) for c in expected_coords], detected

    # Interpolate missing/occluded lines from neighboring detected offsets
    valid_idx = [i for i, v in enumerate(raw_offsets) if v is not None]
    valid_vals = [float(raw_offsets[i]) for i in valid_idx]  # type: ignore[arg-type]
    interp_offsets = np.interp(np.arange(n), valid_idx, valid_vals)

    # Gentle 3-point median smooth to suppress single-line handwriting outliers
    smoothed = interp_offsets.copy()
    for i in range(1, n - 1):
        smoothed[i] = float(np.median(interp_offsets[i - 1 : i + 2]))

    snapped = [int(round(expected_coords[i] + smoothed[i])) for i in range(n)]
    exp_steps = [int(expected_coords[i] - expected_coords[i - 1]) for i in range(1, n)]
    min_gap = max(4, min(12, min(exp_steps) // 2)) if exp_steps else 12
    for i in range(1, n):
        if snapped[i] <= snapped[i - 1] + min_gap:
            snapped[i] = snapped[i - 1] + max(min_gap, exp_steps[i - 1])
    return snapped, detected


def _partition_bands(total: int, band_size: int) -> list[tuple[int, int]]:
    """Partition `range(total)` into contiguous bands of roughly `band_size` (merging 1-item tails)."""
    if total <= 0:
        return []
    step = max(1, int(band_size))
    bands: list[tuple[int, int]] = []
    idx = 0
    while idx < total:
        end = min(total, idx + step)
        bands.append((idx, end))
        idx = end
    # Avoid a degenerate 1-column/1-row tail band when multiple bands exist
    if len(bands) > 1 and (bands[-1][1] - bands[-1][0]) == 1:
        prev_start, _ = bands[-2]
        bands[-2] = (prev_start, bands[-1][1])
        bands.pop()
    return bands


def snap_grid(
    aligned_gray: npt.NDArray[np.uint8],
    bbox_grid: npt.NDArray[np.int64],
    *,
    max_shift: int = 12,
    col_band_size: int = 2,
    row_band_size: int = 5,
    debug_dir: Path | None = None,
) -> tuple[npt.NDArray[np.int64], dict[str, Any]]:
    """Locally snap a `(rows, cols, 4)` table bbox grid to detected printed grid lines.

    Snaps horizontal row lines per column band (handling left-to-right page curl) and
    vertical column lines across row bands (handling top-to-bottom bow). Works for any
    grid dimensions (even or odd column counts, portrait or landscape forms) and falls
    back smoothly to template coordinates wherever lines are faint or occluded.
    """
    h, w = aligned_gray.shape[:2]
    n_rows, n_cols, _ = bbox_grid.shape

    pad = max_shift + 8
    roi_x0 = max(0, int(bbox_grid[:, :, 0].min()) - pad)
    roi_y0 = max(0, int(bbox_grid[:, :, 1].min()) - pad)
    roi_x1 = min(w, int((bbox_grid[:, :, 0] + bbox_grid[:, :, 2]).max()) + pad)
    roi_y1 = min(h, int((bbox_grid[:, :, 1] + bbox_grid[:, :, 3]).max()) + pad)

    roi = aligned_gray[roi_y0:roi_y1, roi_x0:roi_x1]
    roi_h, roi_w = roi.shape[:2]
    inv = cv2.adaptiveThreshold(
        roi,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        10,
    )

    h_klen = max(15, min(45, int(roi_w * 0.15)))
    v_klen = max(15, min(35, int(roi_h * 0.15)))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_klen, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_klen))
    h_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, v_kernel)

    # Expected (n_rows + 1) horizontal boundaries and (n_cols + 1) vertical boundaries in ROI coords
    exp_y = [int(np.median(bbox_grid[r, :, 1])) - roi_y0 for r in range(n_rows)] + [
        int(np.median(bbox_grid[n_rows - 1, :, 1] + bbox_grid[n_rows - 1, :, 3])) - roi_y0
    ]
    exp_x = [int(np.median(bbox_grid[:, c, 0])) - roi_x0 for c in range(n_cols)] + [
        int(np.median(bbox_grid[:, n_cols - 1, 0] + bbox_grid[:, n_cols - 1, 2])) - roi_x0
    ]

    col_bands = _partition_bands(n_cols, col_band_size)
    row_bands = _partition_bands(n_rows, row_band_size)

    col_to_band: dict[int, int] = {}
    for bi, (c0, c1) in enumerate(col_bands):
        for c in range(c0, c1):
            col_to_band[c] = bi

    row_to_band: dict[int, int] = {}
    for bi, (r0, r1) in enumerate(row_bands):
        for r in range(r0, r1):
            row_to_band[r] = bi

    # Snap horizontal lines per column band (handles left-to-right clipboard curl)
    snapped_y_by_band: list[list[int]] = []
    h_detected_total = 0
    for c0, c1 in col_bands:
        px0 = max(0, exp_x[c0] - 4)
        px1 = min(h_lines.shape[1], exp_x[c1] + 4)
        proj_y = h_lines[:, px0:px1].sum(axis=1, dtype=np.float64)
        sy, det = _snap_1d_lines(proj_y, exp_y, max_shift=max_shift)
        snapped_y_by_band.append([y + roi_y0 for y in sy])
        h_detected_total += det

    # Snap vertical lines per row band (handles top-to-bottom page bow)
    snapped_x_by_band: list[list[int]] = []
    v_detected_total = 0
    for r0, r1 in row_bands:
        by0 = max(0, exp_y[r0] - 4)
        by1 = min(v_lines.shape[0], exp_y[r1] + 4)
        proj_x = v_lines[by0:by1, :].sum(axis=0, dtype=np.float64)
        sx, det = _snap_1d_lines(proj_x, exp_x, max_shift=max_shift)
        snapped_x_by_band.append([x + roi_x0 for x in sx])
        v_detected_total += det

    snapped = np.zeros_like(bbox_grid)
    shifts_dx: list[int] = []
    shifts_dy: list[int] = []

    for r in range(n_rows):
        xs = snapped_x_by_band[row_to_band[r]]
        for c in range(n_cols):
            ys = snapped_y_by_band[col_to_band[c]]
            x0 = max(0, min(w - 2, xs[c]))
            x1 = max(x0 + 4, min(w, xs[c + 1]))
            y0 = max(0, min(h - 2, ys[r]))
            y1 = max(y0 + 4, min(h, ys[r + 1]))
            snapped[r, c] = [x0, y0, x1 - x0, y1 - y0]
            shifts_dx.append(abs(x0 - int(bbox_grid[r, c, 0])))
            shifts_dy.append(abs(y0 - int(bbox_grid[r, c, 1])))

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        vis = cv2.cvtColor(aligned_gray, cv2.COLOR_GRAY2BGR)
        for r in range(n_rows):
            for c in range(n_cols):
                x, y, cw, ch = [int(v) for v in snapped[r, c]]
                cv2.rectangle(vis, (x, y), (x + cw, y + ch), (0, 180, 0), 1)
        cv2.imwrite(str(debug_dir / "05_snapped_grid_overlay.png"), vis)

    diag: dict[str, Any] = {
        "grid_snapped": True,
        "max_dx_px": max(shifts_dx) if shifts_dx else 0,
        "max_dy_px": max(shifts_dy) if shifts_dy else 0,
        "mean_abs_dx_px": round(float(np.mean(shifts_dx)), 2) if shifts_dx else 0.0,
        "mean_abs_dy_px": round(float(np.mean(shifts_dy)), 2) if shifts_dy else 0.0,
        "h_lines_detected": h_detected_total,
        "h_lines_total": len(col_bands) * (n_rows + 1),
        "v_lines_detected": v_detected_total,
        "v_lines_total": len(row_bands) * (n_cols + 1),
    }
    LOGGER.info(
        "Snapped %dx%d grid (max shift dx=%d px, dy=%d px; lines H=%d/%d, V=%d/%d)",
        n_rows,
        n_cols,
        diag["max_dx_px"],
        diag["max_dy_px"],
        diag["h_lines_detected"],
        diag["h_lines_total"],
        diag["v_lines_detected"],
        diag["v_lines_total"],
    )
    return snapped, diag


# Backwards-friendly alias
snap_sample_grid = snap_grid


def align_document(
    image: npt.NDArray[np.uint8],
    template_entry: TemplateFeatures,
    *,
    mode: str = "scanner",
    calibration: CameraCalibration | None = None,
    keep_percent: float = 0.2,
    debug_dir: Path | None = None,
) -> AlignmentResult:
    """Unified alignment entrypoint supporting `scanner`, `camera`, and `auto` modes."""
    mode_l = mode.lower().strip()
    if mode_l not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {SUPPORTED_MODES}")

    if mode_l == "scanner":
        return align_scan(image, template_entry, keep_percent=keep_percent)

    if mode_l == "camera":
        return align_camera_scan(
            image,
            template_entry,
            calibration=calibration,
            keep_percent=keep_percent,
            debug_dir=debug_dir,
        )

    # mode == "auto": if calibration is supplied or image looks like a high-res / rotated
    # camera photo relative to the target template, go straight to the camera pipeline;
    # otherwise try fast scanner path and fall back cleanly on failure or poor inliers.
    h, w = image.shape[:2]
    target_landscape = template_entry.width > template_entry.height
    orientation_mismatch = (w > h) != target_landscape
    looks_like_camera = (
        calibration is not None or max(h, w) > 2500 or orientation_mismatch
    )
    if not looks_like_camera:
        try:
            res = align_scan(image, template_entry, keep_percent=keep_percent)
            if res.diagnostics["inliers"] >= 35 and not res.diagnostics["warnings"]:
                return res
            LOGGER.info(
                "Auto mode: scanner alignment had warnings/low inliers; trying camera pipeline."
            )
        except ValueError as err:
            LOGGER.info(
                "Auto mode: scanner alignment failed (%s); falling back to camera pipeline.", err
            )

    return align_camera_scan(
        image,
        template_entry,
        calibration=calibration,
        keep_percent=keep_percent,
        debug_dir=debug_dir,
    )
