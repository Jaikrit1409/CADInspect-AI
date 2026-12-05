# Step 7C.1 independent mounting-site review

The review includes the existing 20 pilot cases. Six carry the original reviewed development statuses with blank localization fields. Fourteen start with blank statuses and coordinates. The original six-case review ZIP, six reviewed annotations and twenty-case blank template are read-only inputs to this step. The browser package contains original full-resolution photo bytes, native CAD crops, exact binary CAD stencils, and optional CAD-projected rectangles. It contains no detector metrics, classifications or candidate centers. The six preloaded classifications come from the earlier human review.

The additional comparisons are AI_sample_CAD--022, --023 and --026 and TestCase2--028. The AI sample sites have separate, single-region CAD hex nut stencils with comparable native support. The TestCase2 lower-left bolt has a distinct dominant visible CAD region and a comparable lower-right site already in the pilot. Local visual review showed fastener-shaped structures in these regions. Their physical identities, occupancy and observed centers remain for the reviewer to establish. These candidates use base photos only. No variant is counted as a separate site. The washer stencils outside the pilot were too fragmented to add as reliable standalone references for this batch. The existing pilot includes washer cases.

## Build and serve

```powershell
.\.venv\Scripts\python.exe scripts/prepare_localization_review.py
.\.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1 --directory outputs/step7c/annotation
```

Run `Start-Process 'http://127.0.0.1:8765/'` from a second PowerShell window. The portable ZIP supports the same Python HTTP server from its extracted directory. See the packaged README for annotation and export instructions.

## Evaluate after manual review

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_localization.py 'C:\path\to\mounting_site_annotations.json'
```

The evaluator uses existing artifacts under `outputs/` and writes `outputs/step7c/localization_evaluation.json` outside the annotation package. Identity uses the CAD stencil bounding-box center on an equal-sized photo grid. Registration uses the saved Step 4 projected box. Classical CV uses the best saved match box, even if ambiguous. Structural uses the Phase 3 observed structural candidate when available. DINOv2 translates the classical pipeline's expected box by the existing native displacement at 448 px when spatial search radius, comparable target patch support and ambiguity checks pass. A method without a saved candidate box has unavailable box IoU. Box centers are method-specific localization proxies. Displacement is candidate minus verified center, with x rightward and y downward. Normalized error divides the Euclidean pixel error by the expected-box diagonal.

Absent annotations, unverified coordinates, and unavailable candidate values yield explicit unavailable states. Step 7C.1 has zero verified coordinate annotations. We cannot yet distinguish mislocalization from weak structural recognition in the failed cases. After review, compare the independently observed centers with each method's center, then check recognition at the verified sites. Preserve uncertainty when identity, occupancy or location cannot be established.

```powershell
node tests/test_annotation_geometry.mjs
.\.venv\Scripts\python.exe -m pytest -q --basetemp .venv/step7c-tests
```
