from __future__ import annotations

import hashlib
import importlib.resources
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from regional_observer_workbook.alignment import align_to_best_page
from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.form_original import (
    list_pages,
    list_regions,
    load,
    load_bounding_boxes,
    load_features,
    load_schema,
)

ROOT = Path(__file__).resolve().parent.parent
PAGES = [
    (FormName.PS2, "page1"),
    (FormName.PS2, "page1-b"),
    (FormName.PS2, "page1-c"),
    (FormName.PS4, "page1"),
    (FormName.PS4, "page1-b"),
]
MAIN_TABLE = {FormName.PS2: "positions", FormName.PS4: "sample-data"}


def test_list_pages():
    assert list_pages(Revision.v2007, FormName.PS2) == ["page1", "page1-b", "page1-c"]
    assert list_pages(Revision.v2007, FormName.PS4) == ["page1", "page1-b"]
    assert list_pages(Revision.v2018, FormName.PS4) == ["page1"]
    assert list_pages(Revision.v2007, FormName.PS3) == []


@pytest.mark.parametrize(("form", "page"), PAGES)
def test_assets_belong_together(form, page):
    schema = load_schema(Revision.v2007, form, page=page)
    features = load_features(Revision.v2007, form, page=page)
    png = (
        importlib.resources.files("regional_observer_workbook.assets")
        .joinpath("2007", form.value, f"{page}.png")
        .read_bytes()
    )
    assert (schema["revision"], schema["form"], schema["page"]) == (
        "2007",
        form.value,
        page,
    )
    assert hashlib.sha256(png).hexdigest() == schema["image"]["sha256"]
    assert features["imageSha256"] == schema["image"]["sha256"]
    size = (schema["image"]["height"], schema["image"]["width"])
    assert load(Revision.v2007, form, page=page).shape == size


@pytest.mark.parametrize(("form", "page"), PAGES)
def test_boxes_are_inside_the_page(form, page):
    height, width = load(Revision.v2007, form, page=page).shape
    for name in list_regions(Revision.v2007, form, page=page):
        boxes = load_bounding_boxes(Revision.v2007, form, name, page=page).reshape(
            -1, 4
        )
        assert (boxes[:, 2:] > 0).all(), name
        assert (boxes[:, :2] >= 0).all(), name
        assert (boxes[:, 0] + boxes[:, 2] <= width).all(), name
        assert (boxes[:, 1] + boxes[:, 3] <= height).all(), name


@pytest.mark.parametrize(
    ("form", "region", "shape"),
    [
        (FormName.PS2, "positions", (23, 15, 4)),
        (FormName.PS2, "start-of-day", (2, 2, 4)),
        (FormName.PS4, "sample-data", (20, 12, 4)),
        (FormName.PS4, "page-totals", (4, 12, 4)),
        (FormName.PS4, "col-1-skj", (1, 2, 4)),
        (FormName.PS4, "col-6-bet", (1, 2, 4)),
    ],
)
def test_every_printing_has_the_same_cells(form, region, shape):
    for page in list_pages(Revision.v2007, form):
        assert (
            load_bounding_boxes(Revision.v2007, form, region, page=page).shape == shape
        )
        assert list_regions(Revision.v2007, form, page=page) == list_regions(
            Revision.v2007, form
        )


def test_ps4_names_match_2018():
    regions_2018 = set(list_regions(Revision.v2018, FormName.PS4))
    assert set(list_regions(Revision.v2007, FormName.PS4)) <= regions_2018


def test_ps2_log_has_two_more_columns_than_2018():
    old = load_schema(Revision.v2007, FormName.PS2)["regions"]["positions"][
        "columnLabels"
    ]
    new = load_schema(Revision.v2018, FormName.PS2)["regions"]["positions"][
        "columnLabels"
    ]
    assert [name for name in old if name not in ("fad", "buoy")] == new


@pytest.mark.parametrize(("form", "page"), PAGES)
def test_schema_matches_the_blank_it_was_built_from(form, page):
    found = importlib.util.spec_from_file_location(
        "build_blank", ROOT / "tools" / "build_blank.py"
    )
    tool = importlib.util.module_from_spec(found)
    found.loader.exec_module(tool)
    path = ROOT / "tools" / "blanks" / "2007" / form.value / f"{page}.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    assert tool.regions(spec) == load_schema(Revision.v2007, form, page=page)["regions"]


@pytest.mark.parametrize("dpi", [150, 200])
@pytest.mark.parametrize(("form", "page"), PAGES)
def test_best_page_finds_the_printing_and_its_cells(form, page, dpi):
    blank = load(Revision.v2007, form, page=page)
    height, width = blank.shape
    scale = dpi / 150
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    moved = corners * scale + np.array(
        [[9, 4], [-6, 12], [-11, -5], [5, -10]], np.float32
    )
    warp = cv2.getPerspectiveTransform(corners, moved)
    size = (round(width * scale), round(height * scale))
    scan = cv2.warpPerspective(blank, warp, size, borderValue=255)
    noise = np.random.default_rng(1).normal(0, 6, scan.shape)
    scan = np.clip(scan + noise, 0, 255).astype(np.uint8)

    best, result = align_to_best_page(scan, Revision.v2007, form)

    assert best == page
    assert set(result.diagnostics["page_inliers"]) == set(
        list_pages(Revision.v2007, form)
    )
    boxes = load_bounding_boxes(Revision.v2007, form, MAIN_TABLE[form], page=page)
    cells = boxes[..., :2].reshape(-1, 1, 2).astype(np.float64)
    on_scan = cv2.perspectiveTransform(cells, warp) / max(1.0, scan.shape[1] / width)
    back = cv2.perspectiveTransform(on_scan, result.homography)
    assert np.abs(back - cells).max() < 2.0


def test_best_page_needs_a_packaged_form():
    with pytest.raises(ValueError, match="No pages packaged"):
        align_to_best_page(
            np.full((200, 200), 255, np.uint8), Revision.v2007, FormName.PS3
        )
