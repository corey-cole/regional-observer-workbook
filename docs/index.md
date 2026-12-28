# Regional Observer Workbook

This library contains utilities for performing OCR on SPC/FFA Regional Observer Workbooks.  It can align scanned documents
to a fixed frame of reference provided by the print master of a form.  It also provides named access to bounding boxes
of form fields in a Pythonic fashion.

Actual OCR happens elsewhere.  See [this repository](https://github.com/corey-cole/ps4-ocr-demo) for a demo of how to use this library and
OCR models from Huggingface Transformers for complete OCR.

## Installation

The library is published to PyPI and can be installed via `pip install regional-observer-workbook` 

## Usage

```python
from regional_observer_workbook.consts import (
    FormName,
    Revision,
)
from regional_observer_workbook.form_original import load, load_bounding_boxes
from regional_observer_workbook.operations import (
    align_to_original,
    get_cell,
    image_as_grayscale,
)

original = load(revision=Revision.v2018, form_name=FormName.PS4)
bbox_grid = load_bounding_boxes(
    revision=Revision.v2018, form_name=FormName.PS4, bbox_name="sample-data"
)

scan_image = image_as_grayscale(cv2.imread("clc_test_scan.png"))
if scan_image is None:
    raise ValueError("Unable to load sample image")

# Scan has been aligned to enable use of "get_cell" method from library
scan_image = align_to_original(
    scan_image,
    original,
    max_features=1500,
    keep_percent=0.2,
)
# species_code_1 contains numpy array representation of the contents
# of the species code half of box #1 from the scanned PS-4
species_code_1 = get_cell(0, 0, scan_image, bbox_grid)
```

### Which form is it?

`identify_form` tells which form an upright scan of a whole page is, from its layout:

```python
from regional_observer_workbook.identify import identify_form

result = identify_form(scan)
if result.match:
    print(result.match.form_name, result.match.part)
else:
    print("Not sure. Perhaps", result.candidates[0].form_name)
```

It knows PS-1 to PS-5, GEN-1 (main sheet), GEN-2 (main sheet), GEN-3, GEN-5 (FAD) and GEN-6 as printed around 2007.
It doesn't know the 2018 edition, and doesn't tell editions or printings apart; `align_to_best_page` picks the printing.

- **It is careful, not complete.** Tested on 4,793 scanned pages, with codes made from other files, it named 75% of them,
  none wrongly. The codes in the library, made from all the files, named one page wrongly. PS-3 (95%) and PS-4 (80%) are named most
  often; PS-2 (57%), GEN-1 and PS-5 (about a third or less) are often left unsure. The first of `candidates` was right for 95% of
  pages.
- **Turn the page upright first.** In tests, no page lying on its side or upside down was given a form, so trying the four turns works.

The codes hold 256 bits for each form. They were made from averages of 41 to 80 pages, and are too short to rebuild
those averages, beyond the rough position of the heaviest print.
