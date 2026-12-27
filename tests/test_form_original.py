from __future__ import annotations

import hashlib

import numpy as np
import pytest

from regional_observer_workbook.consts import (
    FormName,
    PS4_PAGE_TOTALS,
    PS4_SAMPLING_DATA,
    PS4_SAMPLING_PATTERNS,
    Revision,
)
from regional_observer_workbook.form_original import (
    list_regions,
    load,
    load_bounding_boxes,
    load_features,
    load_named_fields,
    load_schema,
)


def test_load_existing_asset():
    img = load(Revision.v2018, FormName.PS4, "page1")
    assert img is not None
    assert isinstance(img, np.ndarray)
    assert img.ndim == 2
    assert img.shape == (1754, 1240)


def test_load_nonexistent_asset():
    with pytest.raises(FileNotFoundError):
        load(Revision.v2018, FormName.PS4, "nonexistent_page")


@pytest.mark.parametrize(
    ("form_name", "region_name", "expected_shape"),
    [
        (FormName.PS4, PS4_SAMPLING_DATA, (20, 12, 4)),
        (FormName.PS4, "sample-data.npy", (20, 12, 4)),
        (FormName.PS4, PS4_PAGE_TOTALS, (4, 12, 4)),
        (FormName.PS4, PS4_SAMPLING_PATTERNS, (2, 24, 4)),
        (FormName.PS4, "col-6-skj", (1, 2, 4)),
        (FormName.PS2, "positions", (23, 13, 4)),
        (FormName.PS2, "start-of-day", (2, 2, 4)),
        (FormName.PS3, "bycatch-landings", (12, 9, 4)),
        (FormName.PS3, "species-of-special-interest", (6, 7, 4)),
    ],
)
def test_load_bounding_boxes_v2_grids(form_name, region_name, expected_shape):
    bboxes = load_bounding_boxes(Revision.v2018, form_name, region_name)
    assert isinstance(bboxes, np.ndarray)
    assert bboxes.dtype == np.int64
    assert bboxes.shape == expected_shape


def test_load_bounding_boxes_missing_region():
    with pytest.raises(KeyError):
        load_bounding_boxes(Revision.v2018, FormName.PS4, "does-not-exist")


def test_load_schema_and_features_integrity():
    for form_name in (FormName.PS2, FormName.PS3, FormName.PS4):
        schema = load_schema(Revision.v2018, form_name)
        features = load_features(Revision.v2018, form_name)
        regions = list_regions(Revision.v2018, form_name)

        assert schema["schemaVersion"] == 2
        assert schema["form"] == form_name.value
        assert len(regions) > 0
        assert features["imageSha256"] == schema["image"]["sha256"]
        assert "orb" in features["algorithms"]
        assert "brisk" in features["algorithms"]


def test_load_named_fields():
    for form_name in (FormName.PS2, FormName.PS3, FormName.PS4):
        regions = list_regions(Revision.v2018, form_name)
        assert all("_" not in name for name in regions), (
            f"Expected kebab-case region names in {form_name.value}, got {regions}"
        )
        field_data = load_named_fields(Revision.v2018, form_name)
        assert isinstance(field_data.observer_name, list)
        assert len(field_data.observer_name) == 4
        assert isinstance(field_data.vessel_name, list)
        assert isinstance(field_data.trip_id, list)
    # Verify sha256 matches packaged page1.png bytes
    import importlib.resources

    png_bytes = (
        importlib.resources.files("regional_observer_workbook.assets")
        .joinpath("2018", "PS-4", "page1.png")
        .read_bytes()
    )
    schema = load_schema(Revision.v2018, FormName.PS4)
    assert hashlib.sha256(png_bytes).hexdigest() == schema["image"]["sha256"]
