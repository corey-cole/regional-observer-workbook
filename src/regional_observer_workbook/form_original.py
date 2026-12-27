from __future__ import annotations

import importlib.resources
import json
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from .consts import (
    FormName,
    Revision,
)


def _asset_dir(revision: Revision, form_name: FormName):
    return importlib.resources.files("regional_observer_workbook.assets").joinpath(
        revision.value,
        form_name.value,
    )


def load(revision: Revision, form_name: FormName, page: str = "page1") -> np.ndarray:
    """Load the original blank form image as a 2D uint8 grayscale NumPy array."""
    with _asset_dir(revision, form_name).joinpath(f"{page}.png").open("rb") as img_file:
        img_array = np.frombuffer(img_file.read(), np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to load image for {revision}, {form_name}, {page}")
    return img


def load_schema(
    revision: Revision,
    form_name: FormName,
    page: str = "page1",
) -> dict[str, Any]:
    """Load the canonical v2 `<page>.schema.json` document for a form page."""
    with _asset_dir(revision, form_name).joinpath(f"{page}.schema.json").open(
        "r", encoding="utf-8"
    ) as schema_file:
        schema: dict[str, Any] = json.load(schema_file)
    return schema


def load_features(
    revision: Revision,
    form_name: FormName,
    page: str = "page1",
) -> dict[str, Any]:
    """Load the precomputed `<page>.features.json` (ORB + BRISK) descriptors for a form page."""
    with _asset_dir(revision, form_name).joinpath(f"{page}.features.json").open(
        "r", encoding="utf-8"
    ) as feat_file:
        features: dict[str, Any] = json.load(feat_file)
    return features


def list_pages(revision: Revision, form_name: FormName) -> list[str]:
    """Return the pages packaged for a form, such as `["page1", "page1-b"]`.

    A letter after the page number is another printing of the same page: the same cells,
    with the columns in slightly different places.
    """
    folder = _asset_dir(revision, form_name)
    if not folder.is_dir():
        return []
    suffix = ".schema.json"
    return sorted(
        item.name.removesuffix(suffix)
        for item in folder.iterdir()
        if item.name.endswith(suffix)
    )


def list_regions(
    revision: Revision,
    form_name: FormName,
    page: str = "page1",
) -> list[str]:
    """Return the ordered list of region names defined in `<page>.schema.json`."""
    schema = load_schema(revision, form_name, page=page)
    return list(schema.get("regions", {}).keys())


def load_bounding_boxes(
    revision: Revision,
    form_name: FormName,
    bbox_name: str,
    page: str = "page1",
) -> np.ndarray:
    """Load a region's bounding boxes as a `(rows, cols, 4)` int64 NumPy array.

    Reads from `<page>.schema.json`. A trailing `.npy` suffix on `bbox_name` is
    stripped automatically for compatibility with legacy callers.
    """
    region_name = bbox_name[:-4] if bbox_name.endswith(".npy") else bbox_name
    schema = load_schema(revision, form_name, page=page)
    regions = schema.get("regions", {})
    if region_name not in regions:
        raise KeyError(
            f"Region {region_name!r} not found in {revision.value}/{form_name.value}/{page}.schema.json"
        )

    region = regions[region_name]
    kind = region.get("kind")
    if kind == "grid":
        return np.asarray(region["grid"], dtype=np.int64)
    if kind == "field":
        return np.asarray([[region["box"]]], dtype=np.int64)
    raise ValueError(f"Unsupported region kind {kind!r} for region {region_name!r}")


# Using "Any" as the return type so that IDEs won't complain about using dot access notation
def load_named_fields(
    revision: Revision,
    form_name: FormName,
    page: str = "page1",
) -> Any:
    """Load all single-field regions from `<page>.schema.json` as a dot-accessible namespace.

    Hyphens in region names (e.g. `observer-name`) are normalized to underscores
    (`observer_name`) so they can be accessed as Python attributes.
    """
    schema = load_schema(revision, form_name, page=page)
    attrs: dict[str, Any] = {}
    for name, region in schema.get("regions", {}).items():
        if region.get("kind") != "field":
            continue
        attr_name = name.replace("-", "_")
        attrs[attr_name] = list(region["box"])
    return SimpleNamespace(**attrs)
