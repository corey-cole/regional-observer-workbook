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
    load_named_fields,
    load_schema,
)

ROOT = Path(__file__).resolve().parent.parent
PAGES = [
    (FormName.PS1, "page1"),
    (FormName.PS2, "page1"),
    (FormName.PS2, "page1-b"),
    (FormName.PS2, "page1-c"),
    (FormName.PS3, "page1"),
    (FormName.PS3, "page1-b"),
    (FormName.PS3, "page1-c"),
    (FormName.PS4, "page1"),
    (FormName.PS4, "page1-b"),
]
MAIN_TABLE = {
    FormName.PS1: "electronics",
    FormName.PS2: "positions",
    FormName.PS3: "bycatch-landings",
    FormName.PS4: "sample-data",
}


def test_list_pages():
    assert list_pages(Revision.v2007, FormName.PS1) == ["page1"]
    assert list_pages(Revision.v2007, FormName.PS2) == ["page1", "page1-b", "page1-c"]
    assert list_pages(Revision.v2007, FormName.PS4) == ["page1", "page1-b"]
    assert list_pages(Revision.v2018, FormName.PS4) == ["page1"]
    assert list_pages(Revision.v2007, FormName.PS3) == ["page1", "page1-b", "page1-c"]
    assert list_pages(Revision.v2007, FormName.PS5) == []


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
        (FormName.PS1, "electronics", (11, 5, 4)),
        (FormName.PS1, "electronics-new", (3, 1, 4)),
        (FormName.PS1, "vms-systems", (2, 1, 4)),
        (FormName.PS2, "positions", (23, 15, 4)),
        (FormName.PS2, "start-of-day", (2, 2, 4)),
        (FormName.PS3, "bycatch-landings", (15, 7, 4)),
        (FormName.PS3, "target-total", (3, 3, 4)),
        (FormName.PS3, "target-discarded", (6, 3, 4)),
        (FormName.PS3, "target-retained", (2, 3, 4)),
        (FormName.PS3, "set-sequence-times", (1, 6, 4)),
        (FormName.PS4, "sample-data", (20, 12, 4)),
        (FormName.PS4, "page-totals", (4, 12, 4)),
        (FormName.PS4, "col-1-skj", (1, 2, 4)),
        (FormName.PS4, "col-6-bet", (1, 2, 4)),
        (FormName.PS4, "sampling-patterns", (2, 30, 4)),
    ],
)
def test_every_printing_has_the_same_cells(form, region, shape):
    for page in list_pages(Revision.v2007, form):
        assert (
            load_bounding_boxes(Revision.v2007, form, region, page=page).shape == shape
        )


def test_names_match_2018():
    for form, page in PAGES:
        if form == FormName.PS1:  # not in the 2018 edition here
            continue
        if form == FormName.PS3:  # laid out differently: see the next test
            continue
        names = set(list_regions(Revision.v2007, form, page=page))
        only_2007 = {"measuring-instrument"} if form == FormName.PS4 else set()
        assert names - set(list_regions(Revision.v2018, form)) == only_2007


def test_ps3_names_that_are_only_in_2007():
    old = set(list_regions(Revision.v2018, FormName.PS3))
    for page in list_pages(Revision.v2007, FormName.PS3):
        names = set(list_regions(Revision.v2007, FormName.PS3, page=page))
        assert names - old == {
            "page-number",
            "page-count",
            "onboard-before-obs-mt",
            "onboard-before-vessel-mt",
            "retained-obs-mt",
            "retained-vessel-mt",
            "onboard-after-obs-mt",
            "onboard-after-vessel-mt",
            "vessel-tonnage-one-set-yn",
            "target-total",
            "target-discarded",
            "target-retained",
            "large-tuna-species",
            "large-tuna-percent",
            "large-tuna-count",
            "comments",
        }


@pytest.mark.parametrize("page", ["page1", "page1-b", "page1-c"])
def test_ps3_boxes_do_not_overlap(page):
    seen = np.zeros(load(Revision.v2007, FormName.PS3, page=page).shape, np.uint8)
    for name in list_regions(Revision.v2007, FormName.PS3, page=page):
        boxes = load_bounding_boxes(Revision.v2007, FormName.PS3, name, page=page)
        for x, y, w, h in boxes.reshape(-1, 4):
            seen[y : y + h, x : x + w] += 1
    assert seen.max() == 1


@pytest.mark.parametrize("page", ["page1", "page1-b", "page1-c"])
def test_ps3_dates_are_day_first(page):
    fields = load_named_fields(Revision.v2007, FormName.PS3, page=page)
    for start in ("set_start", "log_set_start"):
        lefts = [
            getattr(fields, f"{start}_{part}")[0]
            for part in ("dd", "mm", "yy", "hh", "min")
        ]
        assert lefts == sorted(lefts)


@pytest.mark.parametrize(("form", "page"), PAGES)
def test_named_fields_load(form, page):
    fields = load_named_fields(Revision.v2007, form, page=page)
    assert len(fields.observer_name) == 4
    assert len(fields.trip_id) == 4


def test_ps1_boxes_do_not_overlap():
    page = np.zeros(load(Revision.v2007, FormName.PS1).shape, np.uint8)
    inside = {"helicopter-range-unit"}  # printed in the corner of helicopter-range
    for name in set(list_regions(Revision.v2007, FormName.PS1)) - inside:
        boxes = load_bounding_boxes(Revision.v2007, FormName.PS1, name)
        for x, y, w, h in boxes.reshape(-1, 4):
            page[y : y + h, x : x + w] += 1
    assert page.max() == 1


def test_ps1_buoy_counts_come_before_the_comments():
    fields = load_named_fields(Revision.v2007, FormName.PS1)
    cells = load_bounding_boxes(Revision.v2007, FormName.PS1, "electronics")
    for row, count in ((5, fields.gps_buoy_count), (6, fields.echo_buoy_count)):
        assert cells[row, 4, 0] == count[0] + count[2]
        assert cells[row, 4, 0] + cells[row, 4, 2] == cells[0, 4, 0] + cells[0, 4, 2]
        assert cells[row, 4, 1] == count[1]


def test_ps1_has_both_brail_capacities():
    fields = load_named_fields(Revision.v2007, FormName.PS1)
    first, second = fields.brail1_capacity_mt, fields.brail2_capacity_mt
    assert first[0] == second[0] and first[2] == second[2]
    assert first[1] + first[3] == second[1]


def test_ps2_log_has_two_more_columns_than_2018():
    old = load_schema(Revision.v2007, FormName.PS2)["regions"]["positions"][
        "columnLabels"
    ]
    new = load_schema(Revision.v2018, FormName.PS2)["regions"]["positions"][
        "columnLabels"
    ]
    assert [name for name in old if name not in ("fad", "buoy")] == new


@pytest.mark.parametrize(("form", "page"), PAGES)
def test_rebuilding_a_blank_keeps_its_regions(form, page, tmp_path):
    found = importlib.util.spec_from_file_location(
        "build_blank", ROOT / "tools" / "build_blank.py"
    )
    tool = importlib.util.module_from_spec(found)
    found.loader.exec_module(tool)
    if not tool.FONTS.is_dir():
        pytest.skip("needs the Liberation fonts")
    folder = tmp_path / "2007" / form.value
    folder.mkdir(parents=True)
    before = load_schema(Revision.v2007, form, page=page)
    (folder / f"{page}.schema.json").write_text(json.dumps(before), encoding="utf-8")

    path = ROOT / "tools" / "blanks" / "2007" / form.value / f"{page}.json"
    png = tool.build(path, assets=tmp_path)

    after = json.loads((folder / f"{page}.schema.json").read_text(encoding="utf-8"))
    assert after["regions"] == before["regions"]
    assert after["image"]["sha256"] == hashlib.sha256(png.read_bytes()).hexdigest()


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
            np.full((200, 200), 255, np.uint8), Revision.v2007, FormName.PS5
        )


def test_packaged_json_has_a_line_for_each_field():
    """So a change to a form shows up as a readable diff."""
    assets = ROOT / "src" / "regional_observer_workbook" / "assets"
    files = sorted(assets.rglob("*.json"))
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert text.rstrip("\n") == json.dumps(json.loads(text), indent=2), path.name
