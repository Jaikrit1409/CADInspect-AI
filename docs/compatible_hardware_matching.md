# Step 7D.2 compatible real-image hardware matching

Run `.\.venv\Scripts\python.exe scripts/match_hardware.py` from the repository root. The Step 7D.1 baseline is `1c5950791eb68aa11d378cf55485217acd840321`. Its runtime and peak memory are unavailable.

The CLI uses guarded identity and global centers and preserves alternatives and ambiguity from the Step 7D.1 artifacts. It leaves local refinement out and retains the complete original stencil artifacts. Discovery uses the 24 indexed photo cases. It checks CAD family, relative dominant-cluster size, aspect ratio, stencil fill, alpha validity and structural occupied evidence. Normalized name overlap is recorded as a ranking tie-break. Same-photo and cross-photo matches are recorded separately. Matching excludes the target's own assembly/stencil site across variants and nearby overlapping sites within the same photo.

Discovery froze eight eligible automatic candidates, nine cases without sufficient occupied-site support and seven without a unique guarded hardware center. Candidate eligibility is a structural observation, with physical occupancy unverified for automatically selected references. The eligible set contains two TestCase2 bolts, three AI sample hex-nut CAD sites, one additional AI sample hex-nut CAD site and two washer CAD sites. No cross-photo reference passed compatibility for the five human-center targets.

The descriptor combines locally normalized polar gray correlation, radial-relative orientation histograms and normalized radial intensity similarity. It records gradient magnitude, interior texture, annular contrast, polygon and rim measurements. Scale normalization uses the dominant-cluster dimensions. Rotation search spans ±22.5 degrees. DINOv2 was left out of this native-resolution comparison. Low similarity alone supplies no absence vote. High similarity leaves exact component identity unresolved. Close competing references lead to abstention.

## Human-center development diagnostic

The automatic reference set was frozen before the annotation file was read. The automatic reference column below uses that frozen set at human centers, so these results are annotation-assisted localization diagnostics.

| Site | CAD-only | Frozen automatic references | Human-reference oracle |
|---|---|---|---|
| TestCase2--030 | Empty | Uncertain | Empty |
| TestCase2--031 | Uncertain | Uncertain | Uncertain |
| TestCase2--028 | Uncertain | Uncertain | Uncertain |
| AI_sample_CAD--024 | Uncertain | Uncertain | Uncertain |
| AI_sample_CAD--022 | Occupied | Uncertain | Uncertain |

The CAD-only probe reproduced Step 7C.3 with two correct definitive decisions and three abstentions. Frozen automatic references yielded five abstentions. The human-reference oracle gave one correct definitive decision and four abstentions. All three modes made zero incorrect definitive decisions.

For TestCase2, the lower-left bolt had a score of 0.367 and 0.376 against the two upper openings. Its polar correlations were 0.003 and 0.030 even though orientation histogram overlaps were 0.918 and 0.904. Similar aggregate gradient orientations provided weak discrimination. Site --030 retained an empty result because of its own opening evidence. Site --031 lacked sufficient signed rim agreement. The bolt had no compatible human-confirmed occupied peer after self-exclusion.

The AI sample fasteners scored 0.671 against each other. Polar correlation was 0.529 and orientation overlap was 0.972. Lighting, surface texture and local ring differences remained despite compatible CAD scale. The score fell short of the configured 0.82 gate in both directions. Exact nut versus bolt-head identity remains unresolved. No thresholds were retuned against the five examples.

The oracle missed the required four correct definitive decisions with zero errors. The automatic-center evaluation was withheld and the existing production fusion remains unchanged. The reviewed variants remain unresolved. These are five development sites, with no independent generalization estimate or verified box metric.

## Artifacts

The ignored directory `outputs/step7d/hardware_matching/` contains the reference inventory, frozen selection results, per-target feature measurements, oracle evaluation with reasons and five native comparison panels. Runtime and peak working set are recorded in `oracle_evaluation.json`.
