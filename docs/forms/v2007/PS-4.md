# PS-4 — Length Measurement (2007)

{% set form = load_form_data("2007", "PS-4") %}
{% import 'renderers.md' as tables %}

{% set grid_rows %}
{{ tables.render_grid_table(form) }}
{% endset %}

## Description

This document describes the regions defined in `2007/PS-4/page1.schema.json` and its other printings
({{ form.image.width }} × {{ form.image.height }} px @ {{ form.image.dpi }} DPI, portrait).

No original of this edition is available, so the blank is **drawn**, not rendered from a document. The lines and words were
placed from measurements of scanned forms, and some small print is left out. Use it to align scans, not as a copy of the form.
See `tools/build_blank.py`.

## Printings

The 2007 form was printed at least twice, with the same cells but different column widths. Each printing is a page of its own:

| Page | How to tell |
| :--- | :--- |
| `page1` | "LENGTH MEASUREMENT" is in italics; the sample type circles overlap the row below |
| `page1-b` | The title is upright; the circles are beside NORMAL and OTHER |

Using the wrong one puts some columns up to 25 px out. `align_to_best_page` tries them all and says which one it used:

```python
from regional_observer_workbook.alignment import align_to_best_page
from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.form_original import load_bounding_boxes

page, result = align_to_best_page(scan, Revision.v2007, FormName.PS4)
boxes = load_bounding_boxes(Revision.v2007, FormName.PS4, "sample-data", page=page)
```

Look at `result.diagnostics["inliers"]` before using the cells. In tests on 168 scanned forms of both kinds, 9 of the 14
pages with under 100 inliers ended up with a cell more than 8 px out, against 7 of the other 154.

The scan has to be the right way up. If you call `align_scan` yourself, shrink the scan to the blank's width first: 200 DPI
scans align much less reliably at full size. `snap_grid` helps where the paper was bent.

## Grid Regions

All grids use 0-based `(row, col)` indexing, and have the names used for the 2018 form.

| Region Name | Dimensions | Column Labels |
| :--- | :--- | :--- |
{{ grid_rows.strip() }}

## Differences from 2018

- `sample-data`, `page-totals` and `col-1-skj` through `col-6-bet` have the same shape and meaning.
- **Not defined yet:** the header, sampling details and brail pattern, so `load_named_fields` returns nothing. They can't be
  copied from 2018: the set's date is written day, month, year; there are 30 brail columns, not 24; and the sample type is
  "normal" or "other", not grab, spill or other.
