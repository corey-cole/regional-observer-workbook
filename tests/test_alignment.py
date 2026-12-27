"""Unit and integration tests for ORB/BRISK alignment, camera registration, calibration, and grid snapping."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from regional_observer_workbook.alignment import (
    BRISK_MAX_FEATURES,
    BRISK_SCALE,
    ORB_MAX_FEATURES,
    align_camera_scan,
    align_document,
    align_scan,
    build_template_features,
    detect_document_quad,
    load_template_features,
    load_template_features_from_file,
    save_template_features,
    snap_grid,
)
from regional_observer_workbook.camera_calibration import (
    CameraCalibration,
    load_calibration,
    save_calibration,
    undistort_image,
)
from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.form_original import load, load_bounding_boxes
from regional_observer_workbook.operations import align_camera_image_to_original


def _synthesize_phone_photo(
    template_gray: np.ndarray,
    *,
    rotate_90_cw: int = 0,
    add_shadow: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Place a form sheet onto a darker desk canvas with perspective tilt and uneven lighting.

    Returns `(photo_gray, page_corners_in_photo)` where `page_corners_in_photo` are the
    exact `[TL, TR, BR, BL]` template corners projected into `photo_gray` coordinates.
    """
    src = template_gray.copy()
    h, w = src.shape[:2]

    canvas_w = int(round(w * 1.45))
    canvas_h = int(round(h * 1.45))
    desk = np.full((canvas_h, canvas_w), 72, dtype=np.uint8)

    mx = int(round(w * 0.22))
    my = int(round(h * 0.22))
    src_quad = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst_quad = np.array(
        [
            [mx + 25, my + 18],
            [mx + w - 30, my + 35],
            [mx + w - 12, my + h - 22],
            [mx + 15, my + h - 38],
        ],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(src_quad, dst_quad)
    warped = cv2.warpPerspective(src, H, (canvas_w, canvas_h), borderValue=0)
    mask = cv2.warpPerspective(
        np.full((h, w), 255, dtype=np.uint8), H, (canvas_w, canvas_h), borderValue=0
    )
    photo = np.where(mask > 128, warped, desk).astype(np.uint8)

    if add_shadow:
        yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
        illum = 0.68 + 0.32 * (xx / max(1.0, canvas_w)) - 0.12 * (yy / max(1.0, canvas_h))
        photo = np.clip(photo.astype(np.float32) * illum, 0, 255).astype(np.uint8)

    rot = rotate_90_cw % 4
    corners = dst_quad.copy()
    if rot == 1:
        photo = cv2.rotate(photo, cv2.ROTATE_90_CLOCKWISE)
        corners = np.array([[canvas_h - 1 - y, x] for x, y in dst_quad], dtype=np.float32)
    elif rot == 2:
        photo = cv2.rotate(photo, cv2.ROTATE_180)
        corners = np.array(
            [[canvas_w - 1 - x, canvas_h - 1 - y] for x, y in dst_quad], dtype=np.float32
        )
    elif rot == 3:
        photo = cv2.rotate(photo, cv2.ROTATE_90_COUNTERCLOCKWISE)
        corners = np.array([[y, canvas_w - 1 - x] for x, y in dst_quad], dtype=np.float32)
    return photo, corners


def test_load_packaged_template_features_all_forms():
    for form_name in (FormName.PS2, FormName.PS3, FormName.PS4):
        bundle = load_template_features(Revision.v2018, form_name)
        assert "orb" in bundle.algorithms
        assert "brisk" in bundle.algorithms
        orb = bundle.algorithms["orb"]
        brisk = bundle.algorithms["brisk"]
        assert orb.precomputed is True
        assert orb.scale == 1.0
        assert orb.desc_cols == 32
        assert orb.count >= 1000
        assert brisk.precomputed is True
        assert brisk.scale == BRISK_SCALE
        assert brisk.desc_cols == 64
        assert brisk.count == BRISK_MAX_FEATURES


def test_precomputed_features_file_roundtrip(tmp_path: Path):
    bundle = build_template_features(revision=Revision.v2018, form_name=FormName.PS4)
    assert bundle.algorithms["orb"].count == ORB_MAX_FEATURES
    assert bundle.algorithms["brisk"].count == BRISK_MAX_FEATURES

    out_path = tmp_path / "page1.features.json"
    save_template_features(bundle, out_path)
    loaded = load_template_features_from_file(out_path)

    assert loaded.width == bundle.width
    assert loaded.height == bundle.height
    for algo in ("orb", "brisk"):
        orig_e = bundle.algorithms[algo]
        load_e = loaded.algorithms[algo]
        assert load_e.precomputed is True
        assert load_e.scale == orig_e.scale
        assert load_e.count == orig_e.count
        np.testing.assert_array_equal(load_e.points, orig_e.points)
        np.testing.assert_array_equal(load_e.descriptors, orig_e.descriptors)


def test_blank_image_fails_alignment_cleanly():
    bundle = load_template_features(Revision.v2018, FormName.PS4)
    blank = np.full((1754, 1240), 255, dtype=np.uint8)
    for algo in ("orb", "brisk"):
        with pytest.raises(ValueError):
            align_scan(blank, bundle.algorithms[algo])


@pytest.mark.parametrize("form_name", [FormName.PS4, FormName.PS2])
def test_camera_pipeline_handles_portrait_and_landscape_forms(form_name: FormName):
    tmpl = load(Revision.v2018, form_name)
    bundle = load_template_features(Revision.v2018, form_name)
    brisk_entry = bundle.algorithms["brisk"]
    is_landscape = brisk_entry.width > brisk_entry.height

    # Rotate 90 deg CW so portrait/landscape quad re-orientation is also exercised
    photo, photo_corners = _synthesize_phone_photo(tmpl, rotate_90_cw=1, add_shadow=True)
    quad, qinfo = detect_document_quad(photo, target_landscape=is_landscape)
    assert quad is not None
    assert qinfo["quad_detected"] is True
    assert qinfo["quad_landscape_rotated"] is True

    res = align_camera_scan(photo, brisk_entry)
    assert res.aligned_gray.shape == tmpl.shape
    assert res.diagnostics["mode"] == "camera"
    assert res.diagnostics["inliers"] >= 100

    # Verify exact geometric accuracy against ground-truth template corners
    h, w = tmpl.shape[:2]
    expected_corners = np.array(
        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32
    )
    projected = cv2.perspectiveTransform(
        photo_corners.reshape(-1, 1, 2), res.homography
    ).reshape(4, 2)
    corner_errors = np.linalg.norm(projected - expected_corners, axis=1)
    assert float(corner_errors.max()) < 3.0

    # Verify blurred structural correlation against blank template
    t_blur = cv2.GaussianBlur(tmpl[100:-100, 100:-100], (5, 5), 0).ravel().astype(np.float32)
    a_blur = (
        cv2.GaussianBlur(res.aligned_gray[100:-100, 100:-100], (5, 5), 0)
        .ravel()
        .astype(np.float32)
    )
    corr = float(np.corrcoef(t_blur, a_blur)[0, 1])
    assert corr > 0.80


def test_align_document_auto_mode_scanner_and_camera():
    tmpl = load(Revision.v2018, FormName.PS4)
    bundle = load_template_features(Revision.v2018, FormName.PS4)
    brisk_entry = bundle.algorithms["brisk"]

    res_scan = align_document(tmpl, brisk_entry, mode="auto")
    assert res_scan.diagnostics["mode"] == "scanner"
    assert res_scan.aligned_gray.shape == tmpl.shape

    photo, _ = _synthesize_phone_photo(tmpl, rotate_90_cw=1, add_shadow=True)
    res_cam = align_document(photo, brisk_entry, mode="auto")
    assert res_cam.diagnostics["mode"] == "camera"
    assert res_cam.aligned_gray.shape == tmpl.shape
    assert res_cam.diagnostics["inliers"] >= 100


def test_operations_align_camera_image_to_original_wrapper():
    tmpl = load(Revision.v2018, FormName.PS4)
    bundle = load_template_features(Revision.v2018, FormName.PS4)
    photo, _ = _synthesize_phone_photo(tmpl, rotate_90_cw=0, add_shadow=True)
    # With precomputed features
    aligned = align_camera_image_to_original(
        photo, tmpl, template_features=bundle.algorithms["brisk"]
    )
    assert aligned.shape == tmpl.shape
    assert aligned.dtype == np.uint8

    # Without precomputed features (computes BRISK from `original` on the fly)
    aligned_rt = align_camera_image_to_original(photo, tmpl)
    assert aligned_rt.shape == tmpl.shape


@pytest.mark.parametrize(
    ("form_name", "region_name"),
    [
        (FormName.PS4, "sample-data"),
        (FormName.PS2, "positions"),
    ],
)
def test_snap_grid_recovers_page_curl_even_and_odd_cols(form_name: FormName, region_name: str):
    tmpl = load(Revision.v2018, form_name)
    bbox_grid = load_bounding_boxes(Revision.v2018, form_name, region_name)
    h, w = tmpl.shape[:2]

    # Introduce a smooth 5-px sinusoidal vertical bow + 4-px horizontal drift
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = (xx - 4.0 * np.sin(np.pi * yy / h)).astype(np.float32)
    map_y = (yy - 5.0 * np.sin(np.pi * xx / w)).astype(np.float32)
    curled = cv2.remap(tmpl, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=255)

    snapped, diag = snap_grid(curled, bbox_grid, max_shift=12)
    assert snapped.shape == bbox_grid.shape
    assert diag["grid_snapped"] is True
    assert diag["h_lines_detected"] > diag["h_lines_total"] * 0.7
    assert diag["v_lines_detected"] > diag["v_lines_total"] * 0.7
    assert diag["max_dy_px"] >= 2


def test_camera_calibration_roundtrip_and_undistort(tmp_path: Path):
    K = np.array([[2800.0, 0.0, 1500.0], [0.0, 2800.0, 2000.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([-0.08, 0.02, 0.0005, -0.0004, 0.0], dtype=np.float64)
    cal = CameraCalibration(
        camera_model="Test Phone",
        image_width=3000,
        image_height=4000,
        camera_matrix=K,
        dist_coeffs=dist,
        reprojection_error=0.42,
        num_images=12,
    )

    cal_path = tmp_path / "phone.cal.json"
    save_calibration(cal, cal_path)
    loaded = load_calibration(cal_path)

    assert loaded.camera_model == "Test Phone"
    np.testing.assert_allclose(loaded.camera_matrix, K)
    np.testing.assert_allclose(loaded.dist_coeffs, dist)

    # Half-resolution landscape image exercises both orientation transpose and scaling
    K_half_land = loaded.scaled_matrix_for(2000, 1500)
    np.testing.assert_allclose(K_half_land[0, 0], 1400.0)
    np.testing.assert_allclose(K_half_land[0, 2], 1000.0)
    np.testing.assert_allclose(K_half_land[1, 2], 750.0)

    dummy = np.full((600, 800), 200, dtype=np.uint8)
    undist = undistort_image(dummy, loaded, alpha=0.0)
    assert undist.shape == dummy.shape
    assert undist.dtype == np.uint8
