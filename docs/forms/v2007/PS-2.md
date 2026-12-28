# PS-2 — Daily Log (2007)

{% set form = load_form_data("2007", "PS-2") %}
{% import 'renderers.md' as tables %}

{% set grid_rows %}
{{ tables.render_grid_table(form) }}
{% endset %}

{% set field_rows %}
{{ tables.render_field_table(form) }}
{% endset %}

## Description

This document describes the regions defined in `2007/PS-2/page1.schema.json` and its other printings
({{ form.image.width }} × {{ form.image.height }} px @ {{ form.image.dpi }} DPI, landscape).

No original of this edition is available, so the blank is **drawn**, not rendered from a document. The lines and words were
placed from measurements of scanned forms, and some small print is left out. Use it to align scans, not as a copy of the form.
See `tools/build_blank.py`.

## Printings

The 2007 form was printed at least three times, with the same cells but different column widths. Each printing is a page of its own:

| Page | How to tell |
| :--- | :--- |
| `page1` | The "Free schools" tally has no "No." box |
| `page1-b` | It has one, and the last box at the bottom says "Diary" |
| `page1-c` | It has one, and the last box says "reported in diary" |

`page1-c` was measured from far fewer forms than the others, and aligns less closely. Its columns are within 6 px of
`page1-b`, and `align_to_best_page` took 4 of 12 `page1-c` scans for `page1-b`.

Using the wrong one puts some columns up to 16 px out. `align_to_best_page` tries them all and says which one it used:

```python
from regional_observer_workbook.alignment import align_to_best_page
from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.form_original import load_bounding_boxes

page, result = align_to_best_page(scan, Revision.v2007, FormName.PS2)
boxes = load_bounding_boxes(Revision.v2007, FormName.PS2, "positions", page=page)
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

## Named Fields

Load them together with `load_named_fields(Revision.v2007, FormName.PS2, page=page)`, or one at a time by region name with
`load_bounding_boxes`. The names are the same as in 2018.

| Region Name | Python Property | Type |
| :--- | :--- | :--- |
{{ field_rows.strip() }}

## Differences from 2018

- `positions` has two more columns, `fad` and `buoy`, before `comments`. So `comments` is column 14, not 12.
- `start-of-day` is the same: ship's date and time, then UTC date and time.
- The 2018 form adds activity codes 17 and 18.
