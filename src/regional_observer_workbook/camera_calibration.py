"""Optional camera lens calibration & undistortion for phone-captured workbook photos.

Calibrates camera intrinsics (`camera_matrix` K, `dist_coeffs`) from a folder of
chessboard photos and saves a compact JSON profile compatible with both Python
(`regional_observer_workbook.alignment`) and `opencv.js` WASM undistortion.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import numpy.typing as npt

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraCalibration:
    """Camera intrinsics + radial/tangential lens distortion parameters."""

    camera_model: str
    image_width: int
    image_height: int
    camera_matrix: npt.NDArray[np.float64]  # shape (3, 3)
    dist_coeffs: npt.NDArray[np.float64]  # shape (N,) e.g. [k1, k2, p1, p2, k3]
    reprojection_error: float | None = None
    num_images: int | None = None

    def scaled_matrix_for(self, width: int, height: int) -> npt.NDArray[np.float64]:
        """Return camera matrix K scaled (and transposed if rotated 90 deg) for `(width, height)`."""
        cal_w, cal_h = self.image_width, self.image_height
        K = self.camera_matrix.astype(np.float64, copy=True)

        # Handle portrait <-> landscape orientation mismatch cleanly
        cal_landscape = cal_w >= cal_h
        img_landscape = width >= height
        if cal_landscape != img_landscape:
            fx, fy = K[0, 0], K[1, 1]
            cx, cy = K[0, 2], K[1, 2]
            K[0, 0], K[1, 1] = fy, fx
            K[0, 2], K[1, 2] = cy, cx
            cal_w, cal_h = cal_h, cal_w

        sx = width / float(cal_w)
        sy = height / float(cal_h)
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
        return K


def save_calibration(cal: CameraCalibration, path: Path) -> Path:
    """Save `CameraCalibration` to a portable JSON file."""
    payload = {
        "cameraModel": cal.camera_model,
        "imageSize": [int(cal.image_width), int(cal.image_height)],
        "cameraMatrix": cal.camera_matrix.astype(float).tolist(),
        "distCoeffs": cal.dist_coeffs.ravel().astype(float).tolist(),
        "reprojectionErrorPx": cal.reprojection_error,
        "numImages": cal.num_images,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_calibration(path: Path) -> CameraCalibration:
    """Load `CameraCalibration` from JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    img_w, img_h = int(payload["imageSize"][0]), int(payload["imageSize"][1])
    K = np.asarray(payload["cameraMatrix"], dtype=np.float64).reshape(3, 3)
    dist = np.asarray(payload["distCoeffs"], dtype=np.float64).ravel()
    return CameraCalibration(
        camera_model=str(payload.get("cameraModel", path.stem)),
        image_width=img_w,
        image_height=img_h,
        camera_matrix=K,
        dist_coeffs=dist,
        reprojection_error=payload.get("reprojectionErrorPx"),
        num_images=payload.get("numImages"),
    )


def undistort_image(
    image: npt.NDArray[np.uint8],
    calibration: CameraCalibration,
    *,
    alpha: float = 0.0,
) -> npt.NDArray[np.uint8]:
    """Remove radial/tangential lens distortion using a `CameraCalibration` profile.

    `alpha=0.0` crops black curved edges tightly (best for document registration);
    `alpha=1.0` preserves all source pixels with black border margins.
    """
    h, w = int(image.shape[0]), int(image.shape[1])
    K = calibration.scaled_matrix_for(w, h)
    dist = calibration.dist_coeffs.astype(np.float64)
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha, (w, h))
    return cv2.undistort(image, K, dist, None, new_K)


def calibrate_from_chessboard_images(
    image_paths: Sequence[Path],
    cols: int = 9,
    rows: int = 6,
    *,
    square_size_mm: float = 25.0,
    camera_model: str = "Unknown Camera",
    fix_k3: bool = True,
) -> CameraCalibration:
    """Estimate intrinsics + distortion coefficients from chessboard calibration photos.

    `cols` and `rows` are the number of *inner* chessboard corners (e.g. a 10x7
    square board has 9x6 inner corners). Fixes `k3 = 0` by default to prevent
    high-order radial overfitting on smartphone lenses with < 15 shots.
    """
    if len(image_paths) < 3:
        raise ValueError(f"Need at least 3 calibration images, got {len(image_paths)}")

    pattern_size = (int(cols), int(rows))
    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_mm)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    obj_points: list[npt.NDArray[np.float32]] = []
    img_points: list[npt.NDArray[np.float32]] = []
    ref_size: tuple[int, int] | None = None

    for path in image_paths:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            LOGGER.warning("Skipping unreadable image: %s", path)
            continue
        h, w = img.shape[:2]
        if ref_size is None:
            ref_size = (w, h)
        elif (w, h) != ref_size:
            LOGGER.warning(
                "Skipping %s with size %dx%d (expected %dx%d)",
                path,
                w,
                h,
                ref_size[0],
                ref_size[1],
            )
            continue

        found, corners = cv2.findChessboardCornersSB(
            img, pattern_size, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        )
        if not found:
            flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
            found, corners = cv2.findChessboardCorners(img, pattern_size, flags)
            if found:
                corners = cv2.cornerSubPix(img, corners, (11, 11), (-1, -1), criteria)
        if not found:
            LOGGER.info("No %dx%d chessboard found in %s", cols, rows, path.name)
            continue

        obj_points.append(objp)
        img_points.append(corners)
        LOGGER.info("Detected %dx%d corners in %s", cols, rows, path.name)

    if len(obj_points) < 3 or ref_size is None:
        raise ValueError(
            f"Only detected chessboard corners in {len(obj_points)} image(s); need at least 3."
        )

    cal_flags = cv2.CALIB_FIX_K3 if fix_k3 else 0
    rms, K, dist, _, _ = cv2.calibrateCamera(
        obj_points, img_points, ref_size, None, None, flags=cal_flags
    )
    pinhole_flags = (
        cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    )
    pinhole_rms, _, _, _, _ = cv2.calibrateCamera(
        obj_points, img_points, ref_size, None, None, flags=pinhole_flags
    )
    LOGGER.info(
        "Calibration RMS=%.3f px vs zero-distortion pinhole RMS=%.3f px (delta=%.3f px)",
        rms,
        pinhole_rms,
        pinhole_rms - rms,
    )
    return CameraCalibration(
        camera_model=camera_model,
        image_width=ref_size[0],
        image_height=ref_size[1],
        camera_matrix=K,
        dist_coeffs=dist.ravel(),
        reprojection_error=float(rms),
        num_images=len(obj_points),
    )
