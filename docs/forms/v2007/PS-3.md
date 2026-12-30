# PS-3 — Set Details (2007)

{% set form = load_form_data("2007", "PS-3") %}
{% import 'renderers.md' as tables %}

{% set grid_rows %}
{{ tables.render_grid_table(form) }}
{% endset %}

{% set field_rows %}
{{ tables.render_field_table(form) }}
{% endset %}

## Description

This document describes the regions defined in `2007/PS-3/page1.schema.json` and its other printings
({{ form.image.width }} × {{ form.image.height }} px @ {{ form.image.dpi }} DPI, portrait). There's one PS-3 for each set: when it
was made, what was caught, and what was kept or thrown back.

No original of this edition is available, so the blank is **drawn**, not rendered from a document. The lines and words were
placed from measurements of scanned forms, and the shading is left out. Use it to align scans, not as a copy of the form. See
`tools/build_blank.py`.

## Printings

The 2007 form was printed at least three times, with the same cells. Each printing is a page of its own:

| Page | How to tell |
| :--- | :--- |
| `page1` | "SKJ - YFT - BET" is on one line beside "RETAINED", and "of all tuna" is under "% of wgt." |
| `page1-b` | "SKJ - YFT - BET" is on two lines there, and "total catch minus other species" isn't shortened to "other sp." |
| `page1-c` | "SKJ - YFT - BET" is on one line, and "all tuna" is under "% of wgt. of" |

`page1-c` was measured from one workbook only.

```python
from regional_observer_workbook.alignment import align_to_best_page
from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.form_original import load_bounding_boxes

page, result = align_to_best_page(scan, Revision.v2007, FormName.PS3)
boxes = load_bounding_boxes(Revision.v2007, FormName.PS3, "target-retained", page=page)
```

Look at `result.diagnostics["inliers"]` before using the boxes. In tests on 161 scanned forms from every printing, the right
page was always chosen. The worst box of the table of other species was usually under 3 px out, and more than 8 px out on one
form: the one with the fewest inliers, 87. The boxes outside that table weren't measured.

The scan has to be the right way up.

## Grid Regions

All grids use 0-based `(row, col)` indexing.

| Region Name | Dimensions | Column Labels |
| :--- | :--- | :--- |
{{ grid_rows.strip() }}

- `target-total`: whether any was caught, the percentage, and the observer's tonnes.
- `target-discarded`: whether any was discarded, then a fate code and the observer's tonnes, the same again for a second fate,
  and the vessel's tonnes.
- `target-retained`: the observer's tonnes, then the vessel's. The fate code, RWW, is printed.
- `bycatch-landings`: a row for each species and fate.

## Named Fields

Load them together with `load_named_fields(Revision.v2007, FormName.PS3, page=page)`, or one at a time by region name with
`load_bounding_boxes`.

| Region Name | Python Property | Type |
| :--- | :--- | :--- |
{{ field_rows.strip() }}

- `page-number` is also the set number, as there's one page for each set. `page-count` is the number after "OF". They share a box
  on the form, with no line between them. Some observers write the set number again beside "(SET No.)", which puts it in
  `page-count`, below the count.
- `brail1-sum` and `brail2-sum` are numbers of full brails, not tonnes. How much a brail holds is on the PS-1.

## Differences from 2018

- The page number and the count are fields of their own; in 2018 they're together in `page`.
- Dates are day, month, year; in 2018, year, month, day.
- The 2018 form has the brail capacities on this page. In 2007 they're only on the PS-1.
- `bycatch-landings` has 15 rows and no columns for condition. The tuna have tables of their own, by species, instead of
  percentages of small and large fish.
- Species of special interest aren't on this page.
