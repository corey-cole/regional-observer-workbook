"""Draw a blank form from a list of its printed lines and words, and build its assets.

For editions with no original to render. Each `tools/blanks/<revision>/<form>/<page>.json`
says where the printed lines and labels are, and where the tables' cells are. This writes the
three files the library loads for that page: `<page>.png`, `<page>.schema.json` and
`<page>.features.json`. Only the tables' regions come from the list, and the single fields if it
has any. If the page already has a schema, its regions are kept as they are, so fields added in
Form Template Studio aren't lost.

    uv run python tools/build_blank.py            # every blank
    uv run python tools/build_blank.py 2007/PS-4  # one form

Needs the Liberation fonts (`--fonts` says where they are). A different version of Pillow or
OpenCV can change a few pixels, so a rebuild may not give the same bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from regional_observer_workbook.alignment import (
    build_template_features,
    save_template_features,
)
from regional_observer_workbook.consts import FormName, Revision

ROOT = Path(__file__).resolve().parent.parent
BLANKS = ROOT / "tools" / "blanks"
ASSETS = ROOT / "src" / "regional_observer_workbook" / "assets"
FONTS = Path("/usr/share/fonts/truetype/liberation")
DPI = 150
SIZES = {"portrait": (1240, 1754), "landscape": (1754, 1240)}

TITLES = {
    "PS-1": "General Information",
    "PS-2": "Daily Log",
    "PS-3": "Set Details",
    "PS-4": "Length measurement",
}
LOG_COLUMNS = [
    "ships_time", "latitude", "ns", "longitude", "ew", "eez", "activity", "wind_kts",
    "wind_degrees", "sea_state", "detect", "school_assoc", "fad", "buoy", "comments",
]  # fmt: skip


def _label(item: dict[str, Any], fonts: Path) -> Image.Image:
    font = ImageFont.truetype(str(fonts / f"{item['font']}.ttf"), item["size"] * 4)
    left, top, right, bottom = font.getbbox(item["text"])
    word = Image.new("L", (int(right - left) + 16, int(bottom - top) + 16), 255)
    ImageDraw.Draw(word).text((8 - left, 8 - top), item["text"], font=font, fill=0)
    size = (
        max(3, round(word.width / 4 * item["stretch"])),
        max(3, round(word.height / 4)),
    )
    word = word.resize(size, Image.Resampling.LANCZOS)
    return word.rotate(item["rotate"], expand=True) if "rotate" in item else word


def draw(spec: dict[str, Any], fonts: Path = FONTS) -> np.ndarray:
    """The blank as a 2D uint8 page at `DPI`."""
    image = Image.new("L", (spec["width"], spec["height"]), 255)
    pen = ImageDraw.Draw(image)
    for x0, y0, x1, y1, grey in spec["lines"]:
        pen.rectangle((x0, y0, x1, y1), fill=grey)
    for bar in spec["bars"]:
        pen.line(bar, fill=0, width=7)
    for arrow in spec["arrows"]:
        pen.line(arrow, fill=90, width=2)
    page = np.array(image)

    def put(labels: list[dict[str, Any]]) -> None:
        for item in labels:
            word = np.asarray(_label(item, fonts))
            x, y = item["x"], item["y"]
            part = page[y : y + word.shape[0], x : x + word.shape[1]]
            word = word[: part.shape[0], : part.shape[1]]
            if item.get("reversed"):
                np.maximum(part, 255 - word, out=part)
            else:
                np.minimum(part, word, out=part)

    # The circles are printed over some of the words
    put([item for item in spec["labels"] if item.get("under")])
    image = Image.fromarray(page)
    for x, y, rx, ry in spec["ellipses"]:
        ImageDraw.Draw(image).ellipse(
            (x - rx, y - ry, x + rx, y + ry), fill=255, outline=40, width=2
        )
    page = np.array(image)
    put([item for item in spec["labels"] if not item.get("under")])

    page = cv2.GaussianBlur(page, (0, 0), 0.7)
    scale = DPI / spec["dpi"]
    page = cv2.resize(page, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    width, height = SIZES["landscape" if page.shape[1] > page.shape[0] else "portrait"]
    sheet = np.full((height, width), 255, np.uint8)
    part = page[:height, :width]
    sheet[: part.shape[0], : part.shape[1]] = part
    return sheet


def _boxes(rows: list[float], cols: list[float], dpi: int) -> list[list[list[int]]]:
    ys = [round(v * DPI / dpi) for v in rows]
    xs = [round(v * DPI / dpi) for v in cols]
    return [
        [[x, y, x2 - x, y2 - y] for x, x2 in zip(xs, xs[1:])]
        for y, y2 in zip(ys, ys[1:])
    ]


def _grid(
    boxes: list[list[list[int]]], labels: list[str] | None = None
) -> dict[str, Any]:
    region: dict[str, Any] = {"kind": "grid", "rows": len(boxes), "cols": len(boxes[0])}
    if labels:
        region["columnLabels"] = labels
    return {**region, "grid": boxes}


def _field(box: list[float], dpi: int) -> dict[str, Any]:
    x0, y0, x1, y1 = (round(v * DPI / dpi) for v in box)
    return {"kind": "field", "box": [x0, y0, x1 - x0, y1 - y0]}


def regions(spec: dict[str, Any]) -> dict[str, Any]:
    """The form's regions, named as in the 2018 edition where that has them."""
    tables = {
        name: _boxes(t["rows"], t["cols"], spec["dpi"])
        for name, t in spec["tables"].items()
    }
    if spec["form"] == "PS-1":
        main = spec["tables"]["main"]
        for r, c, left in main["starts"]:  # something else is printed before the cell
            x, y, w, h = tables["main"][r][c]
            start = round(left * DPI / spec["dpi"])
            tables["main"][r][c] = [start, y, x + w - start, h]
        return {
            "electronics": _grid(tables["main"], main["labels"]),
            "electronics-new": _grid(tables["new"]),
            "vms-systems": _grid(tables["vms"]),
        } | {name: _field(box, spec["dpi"]) for name, box in spec["fields"].items()}
    if spec["form"] == "PS-3":
        names = {
            "times": "set-sequence-times",
            "total": "target-total",
            "discarded": "target-discarded",
            "retained": "target-retained",
            "other": "bycatch-landings",
        }
        return {
            region: _grid(tables[name], spec["tables"][name]["labels"])
            for name, region in names.items()
        } | {name: _field(box, spec["dpi"]) for name, box in spec["fields"].items()}
    if spec["form"] == "PS-2":
        return {
            "positions": _grid(tables["main"], LOG_COLUMNS),
            "start-of-day": _grid(
                tables["day"][:2]
            ),  # the third row is a printed heading
        }
    found = {
        "page-totals": _grid(tables["summary"]),
        "sample-data": _grid(tables["main"]),
    }
    columns: dict[str, dict[str, Any]] = {}
    for r, names in enumerate(spec["tables"]["totals"]["cells"]):
        for c, name in enumerate(names):
            if name and name.endswith("/count"):
                column, species, _ = name.split("/")
                pair = [tables["totals"][r][c : c + 2]]
                columns[f"col-{column[1:]}-{species.lower()}"] = _grid(
                    pair, ["count", "sum"]
                )
    order = ("skj", "yft", "bet")
    return found | dict(
        sorted(columns.items(), key=lambda kv: (kv[0][:5], order.index(kv[0][-3:])))
    )


def build(path: Path, assets: Path = ASSETS, fonts: Path = FONTS) -> Path:
    spec = json.loads(path.read_text(encoding="utf-8"))
    revision, form, page = spec["revision"], spec["form"], spec["page"]
    out = assets / revision / form
    out.mkdir(parents=True, exist_ok=True)
    blank = draw(spec, fonts)
    png = out / f"{page}.png"
    Image.fromarray(blank).save(png, optimize=True)
    digest = hashlib.sha256(png.read_bytes()).hexdigest()
    schema_file = out / f"{page}.schema.json"
    schema: dict[str, Any] = {
        "schemaVersion": 2,
        "revision": revision,
        "form": form,
        "page": page,
        "title": TITLES[form],
        "regions": regions(spec),
    }
    if schema_file.exists():  # regions added or moved by hand since are kept
        schema = json.loads(schema_file.read_text(encoding="utf-8"))
    schema["image"] = {
        "file": png.name,
        "width": blank.shape[1],
        "height": blank.shape[0],
        "dpi": DPI,
        "sha256": digest,
    }
    schema_file.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")

    features = out / f"{page}.features.json"
    bundle = build_template_features(
        blank, revision=Revision(revision), form_name=FormName(form), page=page
    )
    save_template_features(bundle, features)
    payload = json.loads(features.read_text(encoding="utf-8"))
    algorithms = payload.pop("algorithms")
    payload |= {"imageFile": png.name, "imageSha256": digest, "algorithms": algorithms}
    features.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return png


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "forms", nargs="*", help="Such as 2007/PS-4; every blank if left out"
    )
    parser.add_argument("--fonts", type=Path, default=FONTS)
    args = parser.parse_args()
    for path in sorted(BLANKS.glob("*/*/*.json")):
        form = path.parent.relative_to(BLANKS).as_posix()
        if not args.forms or form in args.forms:
            print(build(path, fonts=args.fonts).relative_to(ROOT))


if __name__ == "__main__":
    main()
