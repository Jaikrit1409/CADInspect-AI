# Step 7D.3 hybrid inspection

## Run

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/inspect_hybrid.py predict
.\.venv\Scripts\python.exe scripts/inspect_hybrid.py predict --reference
.\.venv\Scripts\python.exe scripts/inspect_hybrid.py evaluate
```

Prediction consumes the existing Step 4 projections, classical CV outputs, Step 7D.1 region inventory and saved geometry alternatives. Only evaluation reads the reviewed export. The reference flag attaches the experimental Step 7D.2 comparisons when the artifact exists. Run either prediction command before evaluation, which reads the resulting inventory.

## Decision policy

Hardware uses a unique guarded cluster and the existing classical held-out registration selection to choose identity or the saved global projection. The local estimate, when available from Step 7D.1, remains an alternative. Ambiguous hardware retains its candidate list and abstains. The leading cluster is used for a fixed-center native alpha-aware probe. The complete stencil and all disconnected regions stay available in the record. The existing Step 7B fusion must admit a definitive call, provide a nearby observed candidate and agree with the Step 7C.3 occupancy descriptor. Exact CAD component presence requires component-specific evidence. Empty appearance alone cannot support absence. Thresholds in the existing fusion and structural descriptor remain unchanged. Plates, enclosures and other non-hardware retain existing classical outline and appearance decisions.

The reference-assisted record is optional and has a null status when no compatible occupied support exists for the selected projection. When supported, it inherits the component decision and attaches the appearance rationale. It has no authority to veto or promote CAD-only decisions. Neither reference matching nor DINOv2 is required.

## Result contract, version 1

`outputs/step7d/hybrid/inspection.json` supplies one record per photograph and stencil. Join by `component_id`, or the pair `photo_id` and `stencil_value`. Photo and original labeled mask paths are relative to `data/raw`. `cad_geometry` stores the full CAD bounding box, centroid, region list and raw mask path. To recover the full mask, select the original stencil value from the raw mask. `projected_geometry` stores the existing projection footprint and optional mask path relative to the provenance projection JSON's folder. Image dimensions and photo coordinates are native. Boxes use exclusive maxima. Missing measurements use null. Empty CAD definitions retain no invented footprint.

`localization` stores the selected mounting center, method, quality, ambiguity and alternatives. The local alternative may be absent. `occupancy_evidence` is an appearance diagnostic. Its center is relative to its crop origin, while `localization.center_xy` is in the full photograph. `identity_evidence` records component cues separately. `final_status` drives downstream highlighting and reporting. `decision_rationale`, `evidence_provenance`, and `validity` retain the basis and limits of the decision. Use `reference_assisted` for supplemental evidence. The contract can represent PRESENT, ABSENT, UNCERTAIN and NOT_ASSESSABLE. The pipeline validates record count, uniqueness, statuses and zero-area policy.

## Development results

Across five photos, all 160 records were exported. There were 138 UNCERTAIN and 22 NOT_ASSESSABLE component decisions. Repeated CAD-only prediction produced byte-identical output. The eight reviewed classifications yielded two agreements, both uncertain variants, and six abstentions on definitive labels. There were zero correct or incorrect definitive component decisions, with zero definitive false positives and false negatives and 0% definitive coverage. The Step 7B baseline had one correct absent call on its reviewed subset at TestCase2--031. At the guarded center that case's fixed-point occupancy remained uncertain. The separate appearance probe agreed with five of six definitive occupancy labels and abstained on one. Those cues did not pass the component decision policy. No reviewed case had usable automatic reference support in the selected projection.

| Verified site | Prior union-box identity error, px | Selected center error, px |
|---|---:|---:|
| TestCase2--030 | 7.81 | 7.91 |
| TestCase2--031 | 28.04 | 28.25 |
| AI_sample_CAD--024 | 173.36 | 18.01 |
| TestCase2--028 | 263.64 | 16.19 |
| AI_sample_CAD--022 | 47.46 | 47.02 |
| Paired mean | 104.06 | 23.47 |
| Paired median | 47.46 | 18.01 |
| Paired maximum | 263.64 | 47.02 |

Bounding-box IoU is unavailable. These development results provide no independent accuracy estimate. Engineering verification covers full inventory, the result contract, reproducibility and annotation separation. Functional acceptance remains open because no definitive component decisions were demonstrated. Site-specific localization, occlusion and exact component identity remain unresolved. The measured reference-enabled prediction run took 17.69 seconds with a 328 MiB peak working set. The separate evaluation is in `evaluation.json`.


## Targeted integration correction

The commands above now write to `outputs/step7d/hybrid_corrected/`. The original inspection and evaluation remain in `outputs/step7d/hybrid/`. Their SHA-256 values are recorded in `baseline_hashes.json` in the corrected directory.

The original hybrid fixed the radius at zero and excluded offset structural candidates even when the crop contained them. Hardware structural inspection now uses the saved classical search radius capped by the existing Step 7B structural configuration of 32 px. The standalone descriptor measures both the initial center and a uniquely selected fusion candidate within the existing positional safeguard. The observed probe is used for corroboration when available. Opposing definitive occupancy measurements force uncertainty. The record stores both probes, their crop and native coordinates, and the structural evidence used by fusion. The initialized center remains available as its own localization measurement.

Of 58 localized hardware records, 51 produced raw rim proposals and one produced a qualifying observed fusion candidate. TestCase2--031 recovered an opening candidate at (1816.26, 732.29), 14.83 px from the verified center. The candidate-centered descriptor remained uncertain because signed radial agreement was 0.556 against the existing 0.65 requirement. All 160 final statuses matched the baseline. The eight reviewed cases still contain two agreements on uncertain labels and six abstentions on definitive labels. No new definitive decision was produced. Functional acceptance remains open.

Generate per-photo counts and the separate annotation-assisted audit with `.\.venv\Scripts\python.exe scripts/report_hybrid.py`. The reporting command consumes saved predictions and evaluation. `per_photo_summary.json` lists all four statuses for each photograph. `decision_audit.json` records the eight reviewed decisions, the recovered candidate, and primary reasons and overlapping evidence flags recalculated from corrected predictions.

The corrected outcomes include zero PRESENT and zero ABSENT decisions. Occupancy appearance agreed with five of six definitive reviewed labels. Engineering completeness is accepted for the frozen checkpoint. Functional detection acceptance remains open, independent generalization accuracy is unmeasured, and bounding-box IoU is unavailable.
