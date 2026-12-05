# Step 7C.3 structural recognition recovery

From the repository root, run:

```powershell
.\.venv\Scripts\python.exe scripts/recover_site_structure.py --panels-only
.\.venv\Scripts\python.exe scripts/recover_site_structure.py
```

The five native panels were generated and inspected before adding the descriptor. They show the original photo, grayscale and normalized appearance, gradient strength and orientation, two Canny scales, valid alpha and the separate exact CAD stencil. The two upper TestCase2 sites show smooth interiors within circular boundaries with different directional shading. The lower-left bolt shows localized scratches and edge detail on the face. The AI sample sites show reflective internal details and nearby annular edges. Their exact nut versus bolt-head identity remains unresolved.

The descriptor uses the dominant CAD region to estimate scale while retaining the full stencil for inspection. It measures radial intensity, directional shading, interior and annular texture, edge density, partial rim coverage, polarity agreement, compatible polygon geometry and nested annular evidence. The raised and recessed interpretations refer to appearance. The opening rule requires coherent rim geometry, an outward intensity step and low interior detail. The occupied rule requires concentrated texture and a compatible polygon or rim, with a conflict check for recess-like shading. Exact component identity remains unavailable.

## Human-center diagnostic

All five sites were verified development examples. The previous Step 7C.2 probe produced no specific hardware or opening cue at any of them. The new descriptor made two correct definitive calls and three abstentions with zero incorrect definitive calls.

| Case | Review | Oracle | Rim coverage | Radial step | Signed agreement | Interior / annular texture |
|---|---|---|---:|---:|---:|---:|
| TestCase2--030 | Empty | Empty | 0.92 | +22.0 | +0.91 | 2 / 4 |
| TestCase2--031 | Empty | Uncertain | 0.96 | +20.5 | +0.61 | 4 / 2 |
| TestCase2--028 | Occupied | Uncertain | 0.62 | −24.5 | −0.53 | 9 / 7 |
| AI_sample_CAD--024 | Occupied | Uncertain | 0.88 | −29.0 | −0.52 | 17 / 12 |
| AI_sample_CAD--022 | Occupied | Occupied | 0.69 | −24.0 | −0.58 | 25 / 7 |

No broad-edge polygon fit passed the geometry filter. TestCase2--031 had a strong rim but mixed directional contrast, falling below the common signed agreement gate of 0.65. The lower-left TestCase2 bolt and AI sample upper-right fastener had raised-surface appearance cues but insufficient separation between face and surrounding texture for a definitive call. The AI sample upper-right CAD stencil has 54 islands. A single local scale does not establish which boundary belongs to the expected component.

The lower-left TestCase2 bolt differed from the two upper openings by 5–7 intensity levels in interior texture and about 10–11 levels in annulus-centered radial profile mean absolute difference. The two upper openings differed by about 2.2 levels in that profile. The two AI sample fasteners differed by 8 levels in texture and 9.3 levels in radial profile. These same-photo comparisons are diagnostic and have no effect on CAD-only occupancy decisions.

## Gate and artifacts

The development gate requires both occupancy classes, at least four correct definitive decisions and zero incorrect definitive decisions. The gate failed. Automatic recognition evaluation and fusion integration were withheld. Localization remains a separate blocker, including the 256.61 px Step 7C.2 error at the lower-left TestCase2 bolt. No independent performance estimate was established.

Outputs are under `outputs/step7c/structural_recovery/`. The `panels/` and `overlays/` directories contain five images each. Individual features and same-photo comparisons are in `feature_measurements.json`. Oracle decisions, gate status, runtime, memory and annotation hash are in `oracle_recognition.json`. The run took about 0.84 s and peaked at about 213 MiB.
