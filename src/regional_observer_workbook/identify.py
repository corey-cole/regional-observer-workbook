"""Tell which form a scanned page is from its layout.

A form has the same boxes, lines and shading on every copy. A page is shrunk to a small picture
of where its print is, and compared with a fixed set of +1/-1 patterns. The packaged code for a
form holds one bit for each pattern: which side of zero the average page of that form falls on.
The page is the form whose code it agrees with most, if it agrees well enough and clearly better
than with any other.

The patterns are generated from a fixed word. The codes are far too short to rebuild the average
pages they were made from, beyond the rough position of the heaviest print.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.resources
import json
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from .consts import FormName
from .operations import image_as_grayscale, image_validator

_LONG_SIDE, _SHORT_SIDE = 100, 72  # of the small picture
_EDGE = 0.08  # share of the page left out on each side: scanner bars, punch holes


@dataclass(frozen=True)
class FormMatch:
    """How a page compares with one form."""

    form_name: FormName
    part: (
        str | None
    )  # for forms with more than one layout, such as "pg1" or "instructions"
    likeness: float  # 1 is the most alike, about 0 is unrelated


@dataclass(frozen=True)
class FormIdentity:
    """`match` is None when the page isn't clearly any one form; `candidates` is best first."""

    match: FormMatch | None
    candidates: tuple[FormMatch, ...]


@dataclass(frozen=True)
class _Codes:
    patterns: npt.NDArray[np.float32]
    signs: npt.NDArray[np.float32]  # one row per form
    forms: tuple[tuple[FormName, str | None, bool], ...]  # name, part, taller than wide
    min_likeness: float
    min_lead: float


@functools.cache
def _load_codes() -> _Codes:
    source = importlib.resources.files("regional_observer_workbook.assets")
    data = json.loads(source.joinpath("form_codes.json").read_text(encoding="utf-8"))
    bits, size = data["bits"], _LONG_SIDE * _SHORT_SIDE
    raw = hashlib.shake_256(data["word"].encode()).digest(bits * size // 8)
    patterns = np.unpackbits(np.frombuffer(raw, np.uint8)).reshape(bits, size)
    codes = np.frombuffer(
        bytes.fromhex("".join(f["code"] for f in data["forms"])), np.uint8
    )
    signs = np.unpackbits(codes).reshape(len(data["forms"]), bits)
    return _Codes(
        patterns=patterns.astype(np.float32) * 2 - 1,
        signs=(signs.astype(np.float32) * 2 - 1) / np.sqrt(bits, dtype=np.float32),
        forms=tuple((FormName(f["form"]), f["part"], f["tall"]) for f in data["forms"]),
        min_likeness=data["min_likeness"],
        min_lead=data["min_lead"],
    )


def _picture(gray: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
    """A small copy of where the page's print is, without its margins or even shading.

    The packaged codes only fit pictures made exactly this way.
    """
    height, width = gray.shape
    scale = 288 / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    ink = 255 - cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    detail = cv2.GaussianBlur(ink, (0, 0), 2) - cv2.GaussianBlur(ink, (0, 0), 12)
    rows, cols = detail.shape
    dy, dx = int(rows * _EDGE), int(cols * _EDGE)
    detail = np.ascontiguousarray(detail[dy : rows - dy, dx : cols - dx])
    detail = np.clip(detail / (detail.std() + 1e-6), -3, 3)
    target = (_SHORT_SIDE, _LONG_SIDE) if height >= width else (_LONG_SIDE, _SHORT_SIDE)
    picture = cv2.resize(detail, target, interpolation=cv2.INTER_AREA)
    return picture - picture.mean()


def identify_form(scan: npt.NDArray[np.uint8]) -> FormIdentity:
    """Tell which form an upright flatbed scan of a whole page is.

    Knows PS-1 to PS-5, GEN-1 to GEN-3, GEN-5 and GEN-6 as printed around 2007. The page has to
    be the right way up. It doesn't tell editions or printings apart: use
    `alignment.align_to_best_page` for that.

    Doubtful pages have no `match`, which is common: treat the first of `candidates` as a
    suggestion then.
    """
    image_validator(scan, "scan")
    gray = image_as_grayscale(scan)
    if gray is None:
        raise ValueError("Scanned image could not be converted to grayscale")
    codes = _load_codes()
    picture = _picture(gray)
    answers = codes.patterns @ picture.ravel()
    likeness = codes.signs @ (answers / (np.linalg.norm(answers) + 1e-9))
    tall = picture.shape[0] > picture.shape[1]
    candidates = sorted(
        (
            FormMatch(name, part, round(float(value), 4))
            for (name, part, form_tall), value in zip(
                codes.forms, likeness, strict=True
            )
            if form_tall == tall
        ),
        key=lambda m: -m.likeness,
    )
    first, second = candidates[:2]
    sure = (
        first.likeness >= codes.min_likeness
        and first.likeness - second.likeness >= codes.min_lead
    )
    return FormIdentity(first if sure else None, tuple(candidates))
