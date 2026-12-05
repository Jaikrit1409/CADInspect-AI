# Structural component inspection foundation

Step 7A was committed locally as `2768323aff4edf953fe8c8d60a590cf68083b84a`. Preflight returned 126 passing tests in 15.36 seconds, both dependency checks passed, and all 11 original raw hashes matched the Step 1 inventory. The seven approved files passed the staged whitespace check and the tree was clean before Phase 1.

## Taxonomy and evidence

The family router tokenizes normalized JSON component names. Explicit bolt or screw terms select head and drive geometry, nut terms select a convex five-to-seven-vertex perimeter and a concentric bore, and washer terms select two concentric near-round boundaries. A cover, box or enclosure term selects outline checks and, where supported, line and corner candidates. Conflicting or unsupported names retain a generic contour and gradient path. Names select a search procedure. They do not identify objects in the photograph. Across all 64 CAD definitions the counts are 11 bolts or screws, 33 nuts, 14 washers, three cover plates, two enclosures and one unknown, `slanted_plate`. The 20-case pilot covers five named families.

The detector reads native photo context pixels and projects no additional transform. It uses the existing approximate expected stencil, retains all 8-connected islands and annotates the crop origin for native coordinates. Alpha below 255 is invalid. The detector uses contrast normalization and a native edge-distance map for bounded translations and checks that evidence is distributed across quadrants. For plates, boundary-line and corner proposals represent possible perimeter support, with smaller circular candidates providing potential mounting-pattern evidence. For enclosures, boundary lines and corner candidates track rim or face boundaries where visible. These measurements do not segment surfaces. An ellipse axis ratio permits moderate foreshortening. Strong perspective, reflections and occlusion can still break contours or shift the expected position.

Hardware fitting retains at most six distinct candidate locations per evidence type. A sufficiently closed high-contrast opening smaller than the expected head is a mounting-site cue. A nested opening inside a proposed nut, washer or bolt head is treated as potential bore, inner-ring or drive evidence. A flat region, weak boundary, same-scale recess or missing candidate does not establish an empty site. A small dominant region or invalid support blocks the hardware-specific path. Repeated candidates with similar scores are flagged. Structural thresholds are provisional and fixture-based. No thresholds were adjusted to yield positive labels from the real pilot.

Cached DINOv2 results use the 448 px cap when available. Spatial evidence requires three valid comparable patches and a nonzero bounded search radius. It stays separate and does not determine a structural decision. Real-to-real evidence can be attached by component ID. The structural work starts from a photo crop and expected CAD stencil and runs without DINOv2, a primary photograph, or a same-view reference. The optional source fixture tests this path.

## Commands and outputs

```powershell
.\.venv\Scripts\python.exe scripts/inspect_structural_components.py
.\.venv\Scripts\python.exe scripts/inspect_structural_components.py --real-reference-evidence outputs/step7a/real_reference_evidence.json
.\.venv\Scripts\python.exe scripts/inspect_structural_components.py --without-dino
```

The first and second commands were exercised on the pilot. The final export included the six previously computed real-to-real rows. The evidence is in `outputs/step7b/structural/structural_evidence.json`, with one native-size PNG per case under `outputs/step7b/structural/overlays/`. Cyan traces the expected stencil, pale yellow marks observed photo edges near its best displaced boundary, blue marks geometric line and corner candidates, lavender denotes component-shaped contours, amber denotes candidate mounting geometry, and purple marks invalid alpha. Candidate overlays show geometry only.

## Pilot results

The pilot includes three bolts or screws, eight nuts, four washers, two plates, and three enclosures. There was one distributed outline-support case, four weak or partial outline cases, 13 hardware cases without qualifying specific geometry, and two targets below the resolution gate. All 20 stayed uncertain. There were no qualifying head, bore, concentric ring or mounting-site candidates on this dataset slice. Cached DINOv2 spatial evidence was retained for 11 rows. None of those scores changed an outcome.

| Component ID | Name family | Cue summary | Matched boundary fraction | Search ambiguous | Lines / corners | Component / mounting candidates | Invalid target px |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| AI_sample_CAD--002 | enclosure | weak_or_partial_outline | 0.52 | yes | 0 / 16 | 0 / 0 | 0 |
| AI_sample_CAD--001 | cover_plate | outline_support | 0.65 | no | 0 / 16 | 0 / 0 | 0 |
| AI_sample_CAD--010 | washer | no_specific_geometry | 0.67 | no | 0 / 0 | 0 / 0 | 0 |
| AI_sample_CAD--027 | nut | no_specific_geometry | 0.88 | no | 0 / 0 | 0 / 0 | 0 |
| AI_sample_CAD--028 | nut | insufficient_resolution | - | no | 0 / 0 | 0 / 0 | 0 |
| TestCase2--002 | cover_plate | weak_or_partial_outline | 0.45 | yes | 4 / 16 | 0 / 0 | 0 |
| TestCase2--029 | bolt_or_screw | no_specific_geometry | 0.80 | no | 0 / 0 | 0 / 0 | 0 |
| TestCase2--031 | bolt_or_screw | no_specific_geometry | 0.41 | no | 0 / 0 | 0 / 0 | 0 |
| TestCase2--011 | nut | insufficient_resolution | - | no | 0 / 0 | 0 / 0 | 0 |
| AI_sample_CAD__TestImage--024 | nut | no_specific_geometry | 0.09 | no | 0 / 0 | 0 / 0 | 0 |
| AI_sample_CAD__TestImage2--024 | nut | no_specific_geometry | 0.70 | no | 0 / 0 | 0 / 0 | 0 |
| AI_sample_CAD__TestImage2--002 | enclosure | weak_or_partial_outline | 0.52 | yes | 0 / 16 | 0 / 0 | 304 |
| AI_sample_CAD__TestImage3--025 | nut | no_specific_geometry | 0.48 | no | 0 / 0 | 0 / 0 | 0 |
| AI_sample_CAD__TestImage3--007 | washer | no_specific_geometry | 0.58 | no | 0 / 0 | 0 / 0 | 0 |
| AI_sample_CAD--024 | nut | no_specific_geometry | 0.60 | no | 0 / 0 | 0 / 0 | 0 |
| AI_sample_CAD--025 | nut | no_specific_geometry | 0.58 | no | 0 / 0 | 0 / 0 | 0 |
| AI_sample_CAD--007 | washer | no_specific_geometry | 0.61 | no | 0 / 0 | 0 / 0 | 0 |
| TestCase2--030 | bolt_or_screw | no_specific_geometry | 0.38 | no | 0 / 0 | 0 / 0 | 0 |
| TestCase2--032 | enclosure | weak_or_partial_outline | 0.45 | yes | 0 / 16 | 0 / 0 | 0 |
| AI_sample_CAD__TestImage--010 | washer | no_specific_geometry | 0.09 | no | 0 / 0 | 0 / 0 | 0 |

Boundary fraction measures nearby native edges at the best sampled translation. A high value alone can follow the wrong structure. For example the narrow fragment in `AI_sample_CAD--027` reached 0.88 without a usable polygon-plus-bore. The `TestCase2--031` crop shows part of a circular rim but the native samples did not support a smaller closed dark opening. Two nut stencils have just 18 and 24 px of target area. Disconnected regions, overlapping washer and bolt silhouettes, and ambiguous cover and enclosure translations further limit interpretation. TestImage2 enclosure retained 304 invalid pixels in a much larger expected stencil.

The final measured run took **3.221 s** overall, including **2.300 s** accumulating per-case crop loading and structural extraction. Windows peak working set was **245,452,800 bytes**. This includes Python, native image arrays and overlay rendering. No new DINOv2 inference was run.

## Validation and remaining blockers

Synthetic fixtures exercise circular and polygonal installed hardware, empty mounting holes, a blank surface, illumination and ellipse foreshortening, partial occlusion, invalid alpha, small and disconnected masks, repeated geometry, cover/enclosure edges and corners, unknown names, optional evidence, and the CLI without external evidence. The initial Hough-line path assumed an extra nesting dimension. It was corrected to reshape the observed OpenCV representation and verified by the plate and enclosure fixtures.

All 20 annotation rows remain blank and the file SHA-256 is unchanged. Every one of the 20 overlays was decoded and matched to its source crop dimensions. All 11 original raw hashes match the Step 1 inventory. Both the core and optional environment passed `pip check`. Step 7B remains uncommitted. Generated outputs, weights, caches, optional environments and original raw data are ignored by Git.

For the next evaluation, review the mounting locations and record physical state independently. An aperture candidate will need reliable local registration, enough visible rim, and a verified mounting-site reference for nearby reflective fasteners. Prioritize face-specific landmarks and fixtures with partial arcs, overlapping bolt and washer boundaries, and lighting changes. Measure false decisions and localization only against independently reviewed examples.

The final suite command was `.\.venv\Scripts\python.exe -m pytest -q --basetemp .venv/step7b-final --tb=short`. It returned `152 passed in 16.83s`, including 26 Phase 1 cases. `.\.venv\Scripts\python.exe -m pip check` and `.\models\dinov2-env\Scripts\python.exe -m pip check` both returned `No broken requirements found.`
