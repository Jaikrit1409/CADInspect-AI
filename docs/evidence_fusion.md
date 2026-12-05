# Step 7B Phase 3 mounting-site evaluation

The development target did not pass. The detector recovered one reviewed empty site, preserved both altered-image uncertainties and abstained on the other three definitive labels. The rules were frozen for the first real run. **No thresholds or decision rules were changed after examining the development or unlabeled predictions.**

## Independent annotations and split

The evaluation uses the six exact IDs in the priority ZIP's blank template to define the development split. It validates the separate human-confirmed JSON for these IDs, allowed statuses, field types, optional geometry and the required two/two/two distribution. Labels and free-text notes go into the development evaluation only. The detector consumes review crops, registration and evidence indexes without annotation statuses, text or coordinates. Same-photo comparisons stay within each split. The original reviewed file, blank template and 14 unreviewed cases retain their original labels.

The reviewed status is a visual development label. All six confirmed annotation centers and boxes are null. The locally estimated centers in the notes are approximate and were excluded from localization evaluation. The record for AI_sample_CAD--024 leaves the exact nut versus bolt-head identity unresolved. The two variant records leave physical removal versus alteration or concealment unresolved. The full notes and reviewer provenance remain in the development JSON.

## Evidence and fusion

The existing native structural inspection now proposes partial rims using Hough circles and ellipse fits to edge traces, including open traces. It samples 48 elliptical rays for angular edge coverage, contiguous support, radial edge direction, center-to-context brightness, internal edge coverage and interior texture. Each proposal must have a valid native radius and perspective-compatible axes. The validity mask is applied across the sampled rays, with at least 85% required. A fit is a candidate center and radii in the photo, and a weak arc can also arise from occlusion, illumination or misregistration. Its measured coverage remains in the report.

The engine retains the separate closed component features from structural CV: bolt-head boundary and drive or polygon, nut perimeter and bore, and concentric washer rings. Recess evidence instead requires a distributed partial rim, coherent outward brightening, a darker interior relative to the surrounding local context and limited internal edge coverage. Darkness alone and absence of a closed head contour cannot trigger absence. The opening rule was evaluated only for bolt or screw sites in this phase. Native structural evidence and approximate registration gate decisions. A candidate is withheld when structural cues conflict, fit locations compete or expected support is insufficient. Alpha and incomplete support are visibility limitations. The method cannot establish physical occlusion from an image-quality gap.

Classical CV edge support and competing locations, cached DINOv2 masked appearance and supported spatial matching, and unlabelled same-photograph profiles are recorded as corroboration or localization caveats. None is an occupancy vote on its own. Peers require the same photo and name family, compatible apparent size and rim coverage, then compare normalized radial intensity profiles. The source, scale ratio and profile quality are logged. Optional real-reference change evidence can qualify an appearance anomaly. The primary photograph need not be available and its hardware need not be present. An anomaly alone yields no absence decision.

Thresholds are in the code and the prediction report. In particular opening gates include coverage 0.39, support in five sectors, contiguous fraction 0.15, radial direction agreement 0.69, outward step 9, center at least 12 intensity levels darker than surrounding context, and internal edge coverage at most 0.50. These are heuristic evidence gates. Each decision records supporting and contradictory cues, approximate expected CAD-box center, observed candidate if supported, localization quality and rationale.

## Reviewed development results

| Case | Reviewed | Prediction | Evidence and rationale |
| --- | --- | --- | --- |
| TestCase2--030 | ABSENT | UNCERTAIN | Strong partial rim, 0.92 angular coverage and +23.5 outward step. Its center was only 10.5 intensity levels darker than context and failed the opening gate. |
| TestCase2--031 | ABSENT | ABSENT | 0.94 angular coverage over eight sectors, +23 outward step, center 16 levels darker than context and 0.19 internal edge coverage. Candidate center (1816.1, 732.5) in original photo pixels, with approximate alignment. |
| AI_sample_CAD--024 | PRESENT | UNCERTAIN | Rim evidence had a brighter interior and inward-polarity edge, but no accepted nut perimeter plus bore. Exact hardware identity remains unresolved. |
| AI_sample_CAD--010 | PRESENT | UNCERTAIN | No qualifying concentric ring or partial rim at the expected washer site. |
| AI_sample_CAD__TestImage--024 | UNCERTAIN | UNCERTAIN | Localized appearance anomaly and no distinctive rim or component geometry. Removal versus alteration is unresolved. |
| AI_sample_CAD__TestImage--010 | UNCERTAIN | UNCERTAIN | Appearance anomaly without verified annular geometry or an empty mounting site. |

Three statuses agreed and three differed. Definitive prediction coverage was 1/6 of all reviewed cases and 1/4 among definitively labelled cases. The four definitive labels yielded one true negative, zero true positives, zero false positives and zero wrong definitive false negatives. Abstentions are counted separately, as two missed positive detections and one missed negative detection. Zero definitive false negatives does not mean the system found both positives. This small development check is not an independent accuracy estimate.

### Unlabelled predictions

All 14 were UNCERTAIN and definitive coverage was 0/14:

- AI_sample_CAD--001, --002, --007, --025, --027 and --028
- TestCase2--002, --011, --029 and --032
- AI_sample_CAD__TestImage2--002 and --024
- AI_sample_CAD__TestImage3--007 and --025

No accuracy metrics were computed and no rules were adjusted using those predictions.

## Reproduction and diagnostics

```powershell
.\.venv\Scripts\python.exe scripts/fuse_mounting_evidence.py
.\.venv\Scripts\python.exe scripts/fuse_mounting_evidence.py --without-dino --without-reference --output outputs/step7b/fusion_optional_check
.\.venv\Scripts\python.exe -m pytest -q --basetemp .venv/step7b-fusion-final --tb=short
.\.venv\Scripts\python.exe -m pip check
.\models\dinov2-env\Scripts\python.exe -m pip check
```

Outputs are generated under `outputs/step7b/fusion/`. `overlays/` shows cyan projected stencil, observed structural support, orange sectors of the top partial rim, gray unsupported rim sectors and a white cross when a decision has an observed candidate. `radial/` plots the top rim's sampled intensity profile. `reviewed_mounting_site_comparison.png` is an evaluation-only board and includes reviewed statuses alongside predictions. The independent review ZIP contains no model results. The component evidence, development comparison and full pilot report are in `component_evidence.json`, `development_evaluation.json` and `predictions.json` respectively.

The measured run took 3.434 s with 309,563,392 bytes peak Windows working set. The real-data run with both optional sources disabled completed with the same status counts. All 11 raw hashes match Step 1. Regression verification returned 160 passed in 17.05 seconds, including eight new tests. Both dependency checks returned `No broken requirements found.` No new models were used.

## Unresolved priorities

The six development labels yielded one correct definitive absent classification, three abstentions across four definitive labels, and two correctly preserved uncertain classifications. Generalization accuracy remains unestablished. Localization error remains unmeasured because the reviewed sites have no verified centers or bounding boxes. Functional detection remains open.

- Improve local component registration using landmarks on the same assembly face.
- Improve occupied hardware recognition for reflective and partly obscured fasteners and washers.
- Collect additional independently reviewed mounting sites covering occupied hardware, empty holes, and uncertain cases.
- Verify mounting-site centers in original photograph coordinates and record component boxes where visible.
- Compare against compatible real-image hardware with similar geometry, scale, and viewpoint.
- Evaluate CAD-only and optional reference-assisted inspection separately and report their coverage and errors independently.
