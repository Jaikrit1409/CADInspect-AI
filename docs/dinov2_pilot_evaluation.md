# DINOv2 component evidence evaluation

The approved download and inference completed before the resume request. The resumed work used the saved 20-case results and opened all 87 cached NPZ files with pickle disabled. All global vectors have 384 dimensions, and the spatial arrays are finite and end in 384 channels. All six planned PNGs are intact at 1230 ? 512. No diagnostics needed regeneration after resuming. The prior run had already regenerated those six panels from saved results to avoid a five-pixel display crop. No DINOv2 inference was repeated.

### Model provenance and performance

The source is Meta's clean Apache-2.0 checkout at `7764ea0f912e53c92e82eb78a2a1631e92725fc8`. The shallow Git pack is 2.43 MiB. The official ViT-S/14 checkpoint is 88,283,115 bytes with locally measured SHA-256 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`. No official SHA-256 was found. Reconstructing the multipart ETag using 8 MiB parts matched the ETag from the official endpoint, `0bd1417efc23bdb1d69200156f5a22bc-11`. That is a separate server integrity check. The provenance is indexed in `outputs/step7a/dinov2/checkpoint_provenance.json`. [Meta source revision](https://github.com/facebookresearch/dinov2/commit/7764ea0f912e53c92e82eb78a2a1631e92725fc8) ? [Official checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth)

The ignored optional environment under `models/dinov2-env` used Python 3.13, the existing PyTorch 2.14.0+cpu, NumPy 2.5.3 and Pillow 12.3.0. CPU inference ran with four PyTorch threads and the normal attention fallback. The published implementation emitted warnings for the optional xFormers acceleration path. No package needed installing.

| Measurement | Observed |
| --- | ---: |
| Separate smoke checks | 8 passed |
| Smoke model initialization | 0.735 s |
| Smoke global / spatial shapes | 384 / 4 ? 6 ? 384 |
| Repeated inference maximum absolute delta | 0 at tolerance 1e-6 |
| Identical-image cosine | 1.000 |
| Smoke peak working set | 392,007,680 bytes |
| Pilot wall time | 25.804 s |
| Fresh encodes / cache hits | 87 / 63 |
| Fresh encode median / range | 0.160 s / 0.015?0.520 s |
| Pilot peak working set | 634,638,336 bytes |

Smoke checks verified finite features, normal CPU initialization and inference, exact empirical repeatability, patch occupancy after alpha masking, spatial dimensions, and native pixel-center mapping at 1? and 0.5?. Runtime excludes the source and weights download. Peak is the Windows process working-set high-water mark.

### CAD-to-photo feature results

Each view uses the same native search window under the Step 5 approximate identity transform. The crop retains aspect ratio and never upscales. Padding goes on the bottom and right to complete the 14-pixel patch lattice. Patch centers are mapped through each axis scale using the image pixel-center convention. Target-pooled cosine uses valid target patches. Bounded matching translates eligible patch vectors in whole-patch steps, requires at least three comparable patches and at least 85% valid target support, and flags competing peaks. Some coarse scales leave room for only the zero-offset score, which is recorded separately from a localization candidate.

| Max side | Median global cosine | Median masked cosine | Masked pairs | Spatial scores | Locally searchable | Ambiguous among searchable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 224 | 0.436 | 0.507 | 17/20 | 16/20 | 7/20 | 2/7 |
| 448 | 0.528 | 0.580 | 17/20 | 17/20 | 11/20 | 7/11 |
| 560 | 0.538 | 0.598 | 17/20 | 17/20 | 11/20 | 8/11 |

Five cases had unchanged input scale across all caps because their native crops already fit. Use 448 as a practical next diagnostic cap: 560 added no matching coverage here, and increased ambiguity. Higher medians are appearance scores and provide no evidence of improved accuracy. In context-neutralization controls, the 18-pixel nut's global cosine went from 0.633 to 0.938 while it still had zero usable target patches. TestCase2 bolt 031 rose from 0.265 to 0.475. Removing background changes shared image content, so these controls quantify sensitivity rather than physical visibility.

#### Component-level results at cap 448

Shifts are native pixels in (x, y). A dash means no usable value. A populated spatial score with no shift means the search contained only the expected placement.

| Component ID | CAD name | Global | Masked | Best spatial | Shift (px) | Ambiguous |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| AI_sample_CAD--002 | box | 0.792 | 0.871 | 0.708 | ? | ? |
| AI_sample_CAD--001 | side_cover | 0.802 | ? | ? | ? | ? |
| AI_sample_CAD--010 | large_washer_1 | 0.531 | 0.753 | 0.634 | 0.0, 0.0 | no |
| AI_sample_CAD--027 | hex nut style 1 gradeab_iso-7_BRep_1.003 | 0.537 | 0.565 | 0.430 | 14.0, 0.0 | no |
| AI_sample_CAD--028 | hex nut style 1 gradeab_iso-7_BRep_1.004 | 0.633 | ? | ? | ? | ? |
| AI_sample_CAD--024 | hex nut style 1 gradeab_iso-7_BRep_1.021 | 0.681 | 0.709 | 0.584 | 0.0, 0.0 | no |
| AI_sample_CAD--025 | hex nut style 1 gradeab_iso-7_BRep_1.017 | 0.381 | 0.556 | 0.419 | -14.0, 14.0 | yes |
| AI_sample_CAD--007 | large_washer_4 | 0.799 | 0.839 | 0.731 | ? | ? |
| TestCase2--002 | Side cover-1 | 0.491 | 0.580 | 0.542 | 0.0, 0.0 | no |
| TestCase2--029 | Bolts_M8_3 | 0.577 | 0.582 | 0.519 | ? | ? |
| TestCase2--031 | Bolts_M8_1 | 0.265 | 0.380 | 0.286 | 28.0, -28.0 | yes |
| TestCase2--011 | Nuts_M10_4 | 0.397 | ? | ? | ? | ? |
| TestCase2--030 | Bolts_M8_2 | 0.329 | 0.430 | 0.329 | 0.0, 0.0 | yes |
| TestCase2--032 | Box | 0.525 | 0.583 | 0.501 | ? | ? |
| AI_sample_CAD__TestImage--024 | hex nut style 1 gradeab_iso-7_BRep_1.021 | 0.483 | 0.445 | 0.356 | -17.0, 17.0 | yes |
| AI_sample_CAD__TestImage--010 | large_washer_1 | 0.090 | 0.335 | 0.279 | 0.0, -14.0 | yes |
| AI_sample_CAD__TestImage2--024 | hex nut style 1 gradeab_iso-7_BRep_1.021 | 0.425 | 0.520 | 0.418 | -17.0, 17.0 | yes |
| AI_sample_CAD__TestImage2--002 | box | 0.779 | 0.865 | 0.699 | ? | ? |
| AI_sample_CAD__TestImage3--025 | hex nut style 1 gradeab_iso-7_BRep_1.017 | 0.309 | 0.449 | 0.353 | 0.0, 0.0 | yes |
| AI_sample_CAD__TestImage3--007 | large_washer_4 | 0.785 | 0.793 | 0.605 | ? | ? |

On these same 20 cases CV returned 19 local candidates, flagged 16 as ambiguous, and classified all 20 as uncertain. DINOv2 at 448 supplied 11 searchable offsets, with seven ambiguous. Their median disagreement from the corresponding CV offsets was 31.62 px over 11 pairs, with range 6.40?78.57 px. This is disagreement between methods. Physical localization error requires independently annotated target positions. Likewise the 10?13 px held-out global alignment residual cannot validate local hardware positions. The large box and some dispersed labels become too coarse for whole-patch shifts even when appearance is measurable.

### Paired real-to-real results at cap 448

| Variant / stencil | Primary ? variant global / masked | CAD ? primary global / masked | CAD ? variant global / masked | Change overlap |
| --- | ---: | ---: | ---: | ---: |
| TestImage 024 | 0.737 / 0.434 | 0.681 / 0.709 | 0.483 / 0.445 | 58.97% |
| TestImage 010 | 0.059 / 0.186 | 0.531 / 0.753 | 0.090 / 0.335 | 33.01% |
| TestImage2 024 | 0.673 / 0.687 | 0.681 / 0.709 | 0.425 / 0.520 | 47.66% |
| TestImage2 002 | 0.990 / 0.996 | 0.792 / 0.871 | 0.779 / 0.865 | 0.34% |
| TestImage3 025 | 0.465 / 0.491 | 0.381 / 0.556 | 0.309 / 0.449 | 24.13% |
| TestImage3 007 | 0.993 / 0.925 | 0.799 / 0.839 | 0.785 / 0.793 | 2.35% |

The low masked similarities in several edited hardware regions agree with the existing CV change evidence. TestImage2 024 retains a 0.687 masked cosine despite 47.66% overlap with the change map, showing limited separation by embeddings alone. The box remains globally similar despite 304 invalid target pixels. The saved comparison includes gradient correlation, edge-change counts, and the verified zero-shift aligned primary crop. Neither source has a reviewed physical label.

### Structural inspection priorities

| Part | Next evidence to test after independent review |
| --- | --- |
| Bolts | Center on the mounting hole and compare protruding head and drive outline with independently reviewed empty-hole examples. Use surrounding plate geometry to register the site first. |
| Nuts | Compare a hexagonal perimeter and bore at the intended mounting site. Separate neighboring washers and bolts, and abstain when only tiny disconnected stencil fragments are visible. |
| Washers | Inspect inner and outer rings jointly around a reviewed fastener center. Distinguish a real annulus from a reflection or a neighboring bolt head. |
| Cover plates | Match corners, perimeter and mounting-hole layout on the same face. Require distributed support rather than a single global similarity. |
| Enclosures | Use rim, silhouette and larger face geometry with separate plane checks. Treat global similarity as corroboration and check localized regions such as corners or apertures separately. |

Prioritize the independently reviewed real-to-real mounting reference and component geometry. Retain DINOv2 as an additional appearance cue when target support is sufficient. Before deciding presence or absence, assess a small set of verified positives and negatives with marked target locations and no shared-pixel leakage between tuning and evaluation. Compare definitive coverage, false positives, false negatives and physical localization against the CV baseline. No thresholds were tuned here.

### Artifacts and restrictions

The full 60-row result is `outputs/step7a/dinov2/pilot_results.json`. The separate live run is `outputs/step7a/dinov2_smoke/live_checks.json`. Representative comparisons are under `outputs/step7a/dinov2/visuals/`. The prediction-blind template remains blank for all 20 cases and retains SHA-256 `9a926fe66c5f05b50c444499644757b16a549ba9addb4e628721d6d8f40b0619` through resume. No measured physical detection metrics are available.


## Verification at resume

- `.\.venv\Scripts\python.exe -m pytest -q --basetemp .venv/step7a-resume-tests --tb=short` returned `126 passed in 18.97s`.
- `.\.venv\Scripts\python.exe -m pip check` and `.\models\dinov2-env\Scripts\python.exe -m pip check` each returned `No broken requirements found.`
- The earlier CV-only verification command, `.\.venv\Scripts\python.exe scripts/inspect_components.py --photo TestCase2 --output-dir outputs/step7a/cv_only_verification`, produced 22 uncertain and 10 not-assessable rows. Resume inspected that saved result.
- All 11 raw-file SHA-256 hashes matched the Step 1 inventory. The optional checkout remained clean. The main index and remote listing were empty.
- The prior inference command was `.\models\dinov2-env\Scripts\python.exe scripts/run_dinov2_pilot.py --weights-sha256 b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`. The separate smoke run added `--live-checks-only --output outputs/step7a/dinov2_smoke`. Neither command was rerun during resume.
