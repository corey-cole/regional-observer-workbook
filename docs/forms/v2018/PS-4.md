# PS-4 — Length Measurement Sampling Protocols and Data

{% set form = load_form_data("2018", "PS-4") %}
{% import 'renderers.md' as tables %}

{% set grid_rows %}
{{ tables.render_grid_table(form) }}
{% endset %}

{% set field_rows %}
{{ tables.render_field_table(form) }}
{% endset %}

## Description

This document describes the grid and single-field regions defined in `2018/PS-4/page1.schema.json`
({{ form.image.width }} × {{ form.image.height }} px @ {{ form.image.dpi }} DPI, portrait).

## Grid Regions

Grid regions are loaded via `load_bounding_boxes(Revision.v2018, FormName.PS4, "<region-name>")` as `(rows, cols, 4)` `int64` arrays of `[x, y, w, h]` pixel coordinates:

- `sample-data` (`20 × 12`): species code and length measurement pairs across 6 column-pairs (120 samples per page).
- `sampling-patterns` (`2 × 24`): row `0` holds brail fullness codes and row `1` holds samples per brail across 24 brails.
- `col-1-skj` through `col-6-bet` (18 grids, each `1 × 2` with columns `count`, `sum`): per-column species checksum rows directly below `sample-data`.
    - *Rev. 2018 print note:* The printed blank omits the vertical divider between `count` and `sum` in `col-6-skj`, `col-6-yft`, and `col-6-bet`; these boxes are split at `x = 1109` (aligned with the species/length divider directly above in `sample-data`).
- `page-totals` (`4 × 12`): page-level summary calculations at the bottom of the form.

All grids use 0-based `(row, col)` indexing. In `sample-data`, box 1 is `(0, 0)` (species) and `(0, 1)` (length), box 2 is `(1, 0)` and `(1, 1)`, and box 21 is `(0, 2)` and `(0, 3)`.

| Region Name | Dimensions | Column Labels |
| :--- | :--- | :--- |
{{ grid_rows.strip() }}

## Named Fields

Single fields can be loaded individually via `load_bounding_boxes(...)` using the **Region Name**, or together as attributes via `load_named_fields(Revision.v2018, FormName.PS4)` using the **Python Property** (hyphens normalized to underscores), and cropped with `get_field(aligned_image, box)`.

| Region Name | Python Property | Type |
| :--- | :--- | :--- |
{{ field_rows.strip() }}
