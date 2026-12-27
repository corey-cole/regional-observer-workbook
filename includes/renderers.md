{% macro render_grid_table(schema) -%}
  {%- for name, region in (schema.get('regions', {})).items() -%}
    {%- if region.kind == 'grid' -%}
| `{{ name }}` | {{ region.rows }} × {{ region.cols }} | {{ (region.get('columnLabels', [])) | join(', ') or '—' }} |{{ "\n" }}
    {%- endif -%}
  {%- endfor -%}
{%- endmacro %}
{% macro render_field_table(schema) -%}
  {%- for name, region in (schema.get('regions', {})).items() -%}
    {%- if region.kind == 'field' -%}
| `{{ name }}` | `{{ name | replace('-', '_') }}` | {{ region.get('valueType', 'field') }} |{{ "\n" }}
    {%- endif -%}
  {%- endfor -%}
{%- endmacro %}
