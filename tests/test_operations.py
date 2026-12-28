from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.errors import InvalidImageError
from regional_observer_workbook.form_original import (
    load,
    load_bounding_boxes,
    load_named_fields,
)
from regional_observer_workbook.operations import (
    get_cell,
    get_field,
    has_handwriting,
    has_ink,
    image_validator,
)
import cv2
import numpy as np
import pytest


@pytest.mark.parametrize("row,column", [(4, 5), (0, 5)])
def test_bounds_checking(row, column):
    fake_image = np.zeros((100, 100), dtype=np.uint8)
    fake_bbox = np.zeros((5, 5, 4), dtype=np.int32)
    with pytest.raises(IndexError):
        get_cell(row, column, fake_image, fake_bbox)


class TestImageValidator:
    """Tests for the image_validator function."""

    def test_valid_2d_image(self):
        """Test that a valid 2D uint8 image passes validation."""
        valid_image = np.zeros((100, 100), dtype=np.uint8)
        # Should not raise any exception
        image_validator(valid_image, "test_image")

    def test_valid_3d_image(self):
        """Test that a valid 3D uint8 image passes validation."""
        valid_image = np.zeros((100, 100, 3), dtype=np.uint8)
        # Should not raise any exception
        image_validator(valid_image, "test_image")

    def test_not_ndarray(self):
        """Test that a non-NDArray raises InvalidImageError."""
        with pytest.raises(InvalidImageError, match="test_param is not a NumPy NDArray object"):
            image_validator([1, 2, 3], "test_param")

    def test_not_ndarray_with_different_param_name(self):
        """Test that param name is included in the error message."""
        with pytest.raises(InvalidImageError, match="my_image is not a NumPy NDArray object"):
            image_validator("not an array", "my_image")

    def test_wrong_dimensions_1d(self):
        """Test that a 1D array raises InvalidImageError."""
        image_1d = np.zeros(100, dtype=np.uint8)
        with pytest.raises(InvalidImageError, match="test_image must be a 2D or 3D array"):
            image_validator(image_1d, "test_image")

    def test_wrong_dimensions_4d(self):
        """Test that a 4D array raises InvalidImageError."""
        image_4d = np.zeros((10, 10, 3, 3), dtype=np.uint8)
        with pytest.raises(InvalidImageError, match="test_image must be a 2D or 3D array"):
            image_validator(image_4d, "test_image")

    def test_image_too_small_width(self):
        """Test that an image with width < 10 raises InvalidImageError."""
        small_image = np.zeros((10, 5), dtype=np.uint8)
        with pytest.raises(InvalidImageError, match="test_image image is too small to process"):
            image_validator(small_image, "test_image")

    def test_image_too_small_height(self):
        """Test that an image with height < 10 raises InvalidImageError."""
        small_image = np.zeros((5, 10), dtype=np.uint8)
        with pytest.raises(InvalidImageError, match="test_image image is too small to process"):
            image_validator(small_image, "test_image")

    def test_image_too_small_both_dimensions(self):
        """Test that an image with both dimensions < 10 raises InvalidImageError."""
        small_image = np.zeros((5, 5), dtype=np.uint8)
        with pytest.raises(InvalidImageError, match="test_image image is too small to process"):
            image_validator(small_image, "test_image")

    def test_minimum_valid_size(self):
        """Test that a 10x10 image is valid."""
        min_image = np.zeros((10, 10), dtype=np.uint8)
        # Should not raise any exception
        image_validator(min_image, "test_image")


class TestGetField:
    """Tests for the single-field get_field helper."""

    def test_crops_list_tuple_1d_and_grid_boxes(self):
        img = np.arange(100 * 80, dtype=np.uint8).reshape(100, 80)
        expected = img[20:45, 10:40]

        np.testing.assert_array_equal(get_field(img, [10, 20, 30, 25]), expected)
        np.testing.assert_array_equal(get_field(img, (10, 20, 30, 25)), expected)
        np.testing.assert_array_equal(
            get_field(img, np.array([10, 20, 30, 25], dtype=np.int64)), expected
        )
        np.testing.assert_array_equal(
            get_field(img, np.array([[[10, 20, 30, 25]]], dtype=np.int64)), expected
        )

    def test_preserves_color_channels(self):
        img = np.zeros((100, 80, 3), dtype=np.uint8)
        crop = get_field(img, [5, 10, 20, 15])
        assert crop.shape == (15, 20, 3)

    def test_works_with_load_named_fields_and_load_bounding_boxes(self):
        tmpl = load(Revision.v2018, FormName.PS4)
        fields = load_named_fields(Revision.v2018, FormName.PS4)
        bbox_arr = load_bounding_boxes(Revision.v2018, FormName.PS4, "observer-name")

        crop_from_fields = get_field(tmpl, fields.observer_name)
        crop_from_bbox = get_field(tmpl, bbox_arr)
        np.testing.assert_array_equal(crop_from_fields, crop_from_bbox)
        assert crop_from_fields.shape == (fields.observer_name[3], fields.observer_name[2])

    @pytest.mark.parametrize("bad_box", [[10, 20, 30], [[10, 20, 30, 40]], [10, 20, 0, 10], [10, 20, 10, -5]])
    def test_invalid_box_raises_value_error(self, bad_box):
        img = np.zeros((100, 100), dtype=np.uint8)
        with pytest.raises(ValueError):
            get_field(img, bad_box)

    @pytest.mark.parametrize("oob_box", [[-1, 0, 10, 10], [0, -1, 10, 10], [95, 0, 10, 10], [0, 95, 10, 10]])
    def test_out_of_bounds_raises_index_error(self, oob_box):
        img = np.zeros((100, 100), dtype=np.uint8)
        with pytest.raises(IndexError):
            get_field(img, oob_box)


class TestHasInk:
    """Tests for the standalone background-relative has_ink helper."""

    def test_blank_and_noisy_paper_returns_false(self):
        rng = np.random.default_rng(42)
        paper = np.clip(rng.normal(242, 6, size=(40, 120)), 0, 255).astype(np.uint8)
        assert has_ink(paper) is False
        assert has_ink(np.empty((0, 0), dtype=np.uint8)) is False

    def test_faint_smudge_and_dust_speck_return_false(self):
        # Faint smudge (contrast ~55 < 70)
        smudge = np.full((40, 120), 245, dtype=np.uint8)
        smudge[10:25, 30:60] = 190
        assert has_ink(smudge) is False

        # Tiny 3x3 dust speck (9 px < 12)
        speck = np.full((40, 120), 245, dtype=np.uint8)
        speck[15:18, 40:43] = 20
        assert has_ink(speck) is False

    def test_dark_stroke_grayscale_and_bgr_returns_true(self):
        crop = np.full((40, 120), 245, dtype=np.uint8)
        cv2.line(crop, (20, 10), (35, 30), 40, thickness=2)
        assert has_ink(crop) is True
        assert has_ink(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)) is True

    def test_border_margin_ignores_outer_frame(self):
        framed = np.full((40, 120), 245, dtype=np.uint8)
        framed[:2, :] = 20
        framed[-2:, :] = 20
        framed[:, :2] = 20
        framed[:, -2:] = 20
        assert has_ink(framed, border_margin=0) is True
        assert has_ink(framed, border_margin=3) is False


class TestHasHandwriting:
    """Tests for the template-aware has_handwriting helper."""

    @pytest.mark.parametrize("shift", [(0, 0), (2, 1), (-2, 2), (3, -2)])
    def test_blank_ps4_fields_and_sample_cells_resist_jitter(self, shift):
        tmpl = load(Revision.v2018, FormName.PS4)
        fields = load_named_fields(Revision.v2018, FormName.PS4)
        sample_bboxes = load_bounding_boxes(Revision.v2018, FormName.PS4, "sample-data")

        dx, dy = shift
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(
            tmpl, M, (tmpl.shape[1], tmpl.shape[0]), borderValue=(255, 255, 255)
        )

        for box in (
            fields.observer_name,
            fields.vessel_name,
            fields.trip_id,
            fields.page,
            fields.sampling_protocol_comments,
        ):
            assert has_handwriting(shifted, tmpl, box) is False

        # Every blank sample-data cell (including pre-printed row numbers) stays False
        for row in range(sample_bboxes.shape[0]):
            for col in range(sample_bboxes.shape[1]):
                assert (
                    has_handwriting(
                        get_cell(row, col, shifted, sample_bboxes),
                        get_cell(row, col, tmpl, sample_bboxes),
                    )
                    is False
                )

    def test_blank_ps2_fields_return_false_under_shift(self):
        ps2 = load(Revision.v2018, FormName.PS2)
        ps2_fields = load_named_fields(Revision.v2018, FormName.PS2)
        M = np.float32([[1, 0, -2], [0, 1, 2]])
        shifted = cv2.warpAffine(
            ps2, M, (ps2.shape[1], ps2.shape[0]), borderValue=(255, 255, 255)
        )
        for box in vars(ps2_fields).values():
            if isinstance(box, list) and len(box) == 4:
                assert has_handwriting(shifted, ps2, box) is False

    def test_detects_handwriting_via_box_and_precrop_modes(self):
        tmpl = load(Revision.v2018, FormName.PS4)
        fields = load_named_fields(Revision.v2018, FormName.PS4)
        annotated = tmpl.copy()

        # Write synthetic handwriting inside observer-name and comments
        x, y, w, h = fields.observer_name
        cv2.putText(
            annotated,
            "J. DOE",
            (x + 20, y + h - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (25, 25, 25),
            2,
            cv2.LINE_AA,
        )
        cx, cy, cw, ch = fields.sampling_protocol_comments
        cv2.putText(
            annotated,
            "OK",
            (cx + 30, cy + 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (25, 25, 25),
            2,
            cv2.LINE_AA,
        )

        assert has_handwriting(annotated, tmpl, fields.observer_name) is True
        assert (
            has_handwriting(
                get_field(annotated, fields.observer_name),
                get_field(tmpl, fields.observer_name),
            )
            is True
        )
        assert has_handwriting(annotated, tmpl, fields.sampling_protocol_comments) is True
        assert has_handwriting(annotated, tmpl, fields.vessel_name) is False

    def test_rejects_shifted_edge_border_sliver(self):
        tmpl = np.full((50, 300), 250, dtype=np.uint8)
        scan = tmpl.copy()
        # Simulate a 3 px tall box-border line shifted inward at the bottom edge
        scan[43:46, 10:200] = 60
        assert has_handwriting(scan, tmpl) is False

    def test_mismatched_shapes_raise_value_error(self):
        a = np.full((30, 80), 250, dtype=np.uint8)
        b = np.full((30, 81), 250, dtype=np.uint8)
        with pytest.raises(ValueError, match="must match template shape"):
            has_handwriting(a, b)


