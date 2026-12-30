# Regional Observer Workbook

## Background
This Python library encapsulates the logic for extracting content from SPC/FFA regional observer workbooks.
It maintains blank reference form images, canonical `v2` region schemas (`page1.schema.json`), and precomputed
ORB / half-scale BRISK template descriptors (`page1.features.json`). It also provides alignment pipelines for
both flatbed document scans and phone-camera photos (`regional_observer_workbook.alignment`), including document
quad rectification, shadow flattening, optional lens calibration (`regional_observer_workbook.camera_calibration`),
and local table grid-line snapping (`snap_grid`) for curled pages.

In addition to the library, there is a simple CLI utility that can perform two tasks.  The first task is to extract each unique bounding box to an image.
The second task is to draw the bounding boxes on an aligned scan.  The capabilities are useful as examples of how to use the library as well being visual debugging aids.

The 2007 PS-1 (first page), PS-2, PS-3 and PS-4 are included as well as the 2018 forms. No original of those is available, so their blanks are
drawn from lists of the printed lines and words in `tools/blanks/` by `tools/build_blank.py`.

`regional_observer_workbook.identify` tells which form a scanned page is, for the forms printed around 2007.
