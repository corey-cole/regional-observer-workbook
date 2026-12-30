# PS-1 — General Information (2007)

{% set form = load_form_data("2007", "PS-1") %}
{% import 'renderers.md' as tables %}

{% set grid_rows %}
{{ tables.render_grid_table(form) }}
{% endset %}

{% set field_rows %}
{{ tables.render_field_table(form) }}
{% endset %}

## Description

This document describes the regions defined in `2007/PS-1/page1.schema.json`
({{ form.image.width }} × {{ form.image.height }} px @ {{ form.image.dpi }} DPI, portrait): the trip, the vessel, its gear and
its electronics.

Only the first page of the form is defined. The second page, with the crew, and the instructions aren't.

No original of this edition is available, so the blank is **drawn**, not rendered from a document. The lines and words were
placed from measurements of scanned forms. Use it to align scans, not as a copy of the form. See `tools/build_blank.py`.

**A filled-in PS-1 holds personal data:** the observer's and the owner's names, and the vessel's phone numbers and email address.
Crop only the regions you need.

## Aligning a scan

```python
from regional_observer_workbook.alignment import align_to_best_page
from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.form_original import load_named_fields
from regional_observer_workbook.operations import get_field

page, result = align_to_best_page(scan, Revision.v2007, FormName.PS1)
fields = load_named_fields(Revision.v2007, FormName.PS1, page=page)
capacity = get_field(result.aligned_gray, fields.brail1_capacity_mt)
```

Look at `result.diagnostics["inliers"]` before using the boxes. In tests on 59 scanned forms, all of one printing, the worst
box of a page was usually under 2 px out. It was more than 8 px out on 6 pages: 4 of the 5 with under 100 inliers, and 2 of the
other 54.

The scan has to be the right way up.

## Grid Regions

All grids use 0-based `(row, col)` indexing.

| Region Name | Dimensions | Column Labels |
| :--- | :--- | :--- |
{{ grid_rows.strip() }}

The rows of `electronics` are three empty ones for new equipment, whose names are in `electronics-new`, then bird radar, sonar,
GPS buoys, echo sounding buoy, net depth instrumentation, Doppler current meter, VMS-1 and VMS-2.

- *GPS buoys and echo sounding buoy (rows 5 and 6):* the number of buoys comes before the comments, so those cells start further
  right. The numbers are `gps-buoy-count` and `echo-buoy-count`.
- *VMS (rows 9 and 10):* "ALC" is printed under `usage`, and "Seals intact Y / N / N/A" under `comments`. The names of the
  systems are in `vms-systems`.

## Named Fields

Load them together with `load_named_fields(Revision.v2007, FormName.PS1)`, or one at a time by region name with
`load_bounding_boxes`. Fields ending in `-yn` and `-unit` have printed choices, one of which is circled.

| Region Name | Python Property | Type |
| :--- | :--- | :--- |
{{ field_rows.strip() }}
