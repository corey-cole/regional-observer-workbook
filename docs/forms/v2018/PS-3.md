# PS-3 — Set Details

{% set form = load_form_data("2018", "PS-3") %}
{% import 'renderers.md' as tables %}

{% set grid_rows %}
{{ tables.render_grid_table(form) }}
{% endset %}

{% set field_rows %}
{{ tables.render_field_table(form) }}
{% endset %}

## Description

This document describes the grid and single-field regions defined in `2018/PS-3/page1.schema.json`
({{ form.image.width }} × {{ form.image.height }} px @ {{ form.image.dpi }} DPI, portrait).

## Grid Regions

Grid regions are loaded via `load_bounding_boxes(Revision.v2018, FormName.PS3, "<region-name>")` as `(rows, cols, 4)` `int64` arrays of `[x, y, w, h]` pixel coordinates (0-based `(row, col)` indexing):

- *Jagged-row note:* In `species-of-special-interest` (`6 × 7`), column `6` (`comments`) has per-cell right-edge overrides on rows `4` and `5` to match the stepped printed layout adjacent to *"Due to gear break / bycatch mitigation"* and *"estimates"*.

| Region Name | Dimensions | Column Labels |
| :--- | :--- | :--- |
{{ grid_rows.strip() }}

## Named Fields

Single fields can be loaded individually via `load_bounding_boxes(...)` using the **Region Name**, or together as attributes via `load_named_fields(Revision.v2018, FormName.PS3)` using the **Python Property** (hyphens normalized to underscores), and cropped with `get_field(aligned_image, box)`.

| Region Name | Python Property | Type |
| :--- | :--- | :--- |
{{ field_rows.strip() }}
