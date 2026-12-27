from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.errors import InvalidImageError
from regional_observer_workbook.form_original import (
    load,
    load_bounding_boxes,
    load_named_fields,
)
from regional_observer_workbook.operations import get_cell, get_field, image_validator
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

