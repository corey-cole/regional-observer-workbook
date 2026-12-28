from __future__ import annotations

import cv2
import numpy as np
import pytest

from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.errors import InvalidImageError
from regional_observer_workbook.form_original import list_pages, load
from regional_observer_workbook.identify import _load_codes, identify_form


def test_codes_are_whole():
    codes = _load_codes()
    assert codes.patterns.shape == (256, 7200)
    assert codes.signs.shape == (12, 256)
    assert len(set(codes.forms)) == 12
    assert len(np.unique(codes.signs, axis=0)) == 12


@pytest.mark.parametrize("page", list_pages(Revision.v2007, FormName.PS4))
def test_names_the_2007_ps4(page):
    result = identify_form(load(Revision.v2007, FormName.PS4, page=page))
    assert result.match is not None
    assert (result.match.form_name, result.match.part) == (FormName.PS4, None)
    assert result.candidates[0] == result.match


@pytest.mark.parametrize("dpi", [100, 200])
def test_size_and_colour_do_not_matter(dpi):
    blank = load(Revision.v2007, FormName.PS4)
    scan = cv2.resize(
        blank, None, fx=dpi / 150, fy=dpi / 150, interpolation=cv2.INTER_AREA
    )
    result = identify_form(cv2.cvtColor(scan, cv2.COLOR_GRAY2BGR))
    assert result.match is not None
    assert result.match.form_name == FormName.PS4


@pytest.mark.parametrize("page", list_pages(Revision.v2007, FormName.PS2))
def test_never_calls_an_empty_2007_ps2_another_form(page):
    # Filled-in pages are recognised better: the codes come from those, not from blanks
    match = identify_form(load(Revision.v2007, FormName.PS2, page=page)).match
    assert match is None or match.form_name == FormName.PS2


@pytest.mark.parametrize("form", [FormName.PS2, FormName.PS3, FormName.PS4])
def test_does_not_guess_at_an_edition_it_does_not_know(form):
    assert identify_form(load(Revision.v2018, form)).match is None


@pytest.mark.parametrize("shape", [(1754, 1240), (1240, 1754)])
def test_blank_paper_and_noise_have_no_match(shape):
    noise = np.random.default_rng(1).integers(0, 256, shape, dtype=np.uint8)
    assert identify_form(noise).match is None
    assert identify_form(np.full(shape, 255, np.uint8)).match is None


def test_rejects_what_is_not_an_image():
    with pytest.raises(InvalidImageError):
        identify_form(np.zeros((1754, 1240), np.float32))
