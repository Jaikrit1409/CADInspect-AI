# Step 7C.2 local mounting-site registration

## Reproduce

Run from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe scripts/register_local_sites.py
.\.venv\Scripts\python.exe scripts/register_local_sites.py --without-dino --output outputs/step7c/local_registration/without_dino
.\.venv\Scripts\python.exe -m pytest -q --basetemp .venv/step7c2-final
node tests/test_annotation_geometry.mjs
```

The CLI uses the existing Step 4 projected components, the classical CV artifact set, cached Step 7A DINOv2 results when available, and the Step 7C.1 review package. Keep the reviewed export in `outputs/step7c/annotation/reviewed_annotations.json`. It contains 24 rows, eight classifications, five verified centers and zero observed boxes. The CLI leaves it unchanged. Automatic predictions for all indexed cases are written before the annotation file is read for evaluation. Only the five verified centers contribute to metrics. Outputs are ignored by Git.

## Method

Initialize with the bounding-box midpoint of the globally projected CAD stencil. Warp CAD context to the native photo grid, preserve stencil islands and use alpha-aware support. Match edges outside the stencil and immediate target neighborhood, weighting distance and contrast-invariant gradient orientation. This gives plate boundaries and other nearby edges a role without requiring visible hardware at the expected center. Search residual translations up to 32 px and scales from 0.94 to 1.06. Partial circular and elliptical rims can propose or support a center for hardware sites regardless of occupancy. Cached 448 px DINOv2 can supply a small score bonus after patch-support, search-range and ambiguity checks. Both weak context and competing spatial peaks can cause abstention. The score is a heuristic.

Identity, global and classical CV use their respective stencil or candidate box centers. The classical baseline retains the top candidate on ambiguous rows for diagnosis. The DINOv2 baseline translates the saved classical pipeline expected position by a supported native displacement. The local estimate uses the explicit refined center. Euclidean error and signed x/y displacement use native pixels. Normalized error divides by the global projected box diagonal. All box IoU fields are unavailable. The script writes predicted centers and candidate details in `automatic_predictions.json`, full per-site metrics in `evaluation.json`, and five overlays in `overlays/`.

## Development localization results

Each method cell shows predicted coordinates followed by Euclidean error in pixels. A dash indicates unavailable.

| Case | Verified center | Identity | Global | Classical CV | DINOv2 448 | Local |
|---|---|---|---|---|---|---|
| TestCase2--030 | (1128, 725) | (1133, 719) / 7.81 | (1128.5, 727) / 2.06 | (1145, 716) / 19.24 | — | (1128.5, 723) / 2.06 |
| TestCase2--031 | (1806, 743) | (1827.5, 725) / 28.04 | (1819.5, 731.5) / 17.73 | (1797.5, 750) / 11.01 | — | (1820.5, 733.5) / 17.33 |
| AI_sample_CAD--024 | (2823, 1019) | (2705, 892) / 173.36 | (2698.5, 877.5) / 188.47 | (2737, 864) / 177.26 | (2705, 892) / 173.36 | Ambiguous |
| TestCase2--028 | (1144, 1249) | (888, 1312) / 263.64 | (889.5, 1308) / 261.25 | (889, 1325) / 266.08 | — | (895.5, 1313) / 256.61 |
| AI_sample_CAD--022 | (2689, 2008) | (2675.5, 1962.5) / 47.46 | (2667.5, 1963) / 49.87 | (2661.5, 1974.5) / 43.34 | — | Ambiguous |

| Method | Coverage | Median px | Mean px | Maximum px |
|---|---:|---:|---:|---:|
| Identity | 5/5 | 47.46 | 104.06 | 263.64 |
| Global | 5/5 | 49.87 | 103.88 | 261.25 |
| Classical CV | 5/5 | 43.34 | 103.39 | 266.08 |
| DINOv2 | 1/5 | 173.36 | 173.36 | 173.36 |
| Local | 3/5 | 17.33 | 92.00 | 256.61 |

On the three sites with comparable predictions, the local mean error improved by 7.83 px against identity, 1.68 px against global, and 6.78 px against classical. Local tied global on --030, improved by 0.40 px on --031 and 4.64 px on --028. Classical was 6.32 px closer on --031. All five classical candidates were flagged ambiguous in the saved artifacts. Local made two explicit ambiguity abstentions. There was no site shared by accepted local and supported DINOv2 predictions.

## Recognition diagnostic

Use the same projected stencil shape and zero additional search at each center. Only the test location changes, including for the human-center oracle. The table shows boundary coverage. Every available extraction reported no specific component or opening geometry.

| Case | Global | Automatic | Human-center oracle |
|---|---:|---:|---:|
| TestCase2--030 | 25.4% | 19.8% | 22.1% |
| TestCase2--031 | 4.8% | 5.0% | 26.7% |
| AI_sample_CAD--024 | 35.6% | — | 19.2% |
| TestCase2--028 | 57.1% | 45.4% | 0.0% |
| AI_sample_CAD--022 | 36.5% | — | 26.5% |

Both localization and structural evidence limit this checkpoint. Large initialization errors exceed the bounded search. Disconnected CAD stencil fragments can pull the box midpoint away from the intended fastener, particularly on TestCase2--028, where even a locally accepted match was far from the verified site. Better placement improved edge support on TestCase2--031, but the fixed-center structural probe still did not identify an opening. TestCase2--030 was already within 2.1 px under global registration and still yielded no specific geometry. A verified center alone does not resolve a fragmented stencil, poor shape correspondence, or insufficient occupied-hardware cues. These observations apply to five development sites. Oracle output stays out of automatic performance, and no recognition or generalization accuracy was estimated.

The default run took 9.26 seconds end to end, including 6.72 seconds for the 24 automatic searches, with a peak process working set of 490,659,840 bytes (468 MiB).
