# CADInspect AI — Final Technical Results

## Project overview

CADInspect AI is an experimental computer vision
inspection system for comparing CAD assemblies
with real-world photographs.

The system provides two inspection modes:

1. CAD-only inspection.
2. Reference-assisted visual anomaly inspection.

## Implemented capabilities

- Dataset validation and structured component mapping.
- CAD stencil-based component extraction.
- Global and local image registration experiments.
- Classical computer vision and structural analysis.
- Qwen vision-language model experimentation.
- DINOv2 feature-based matching.
- Grounding DINO mounting-site localization.
- Reference-assisted visual change detection.
- Alignment sensitivity analysis.
- Annotated CAD and photograph visualization.
- Structured JSON inspection reports.
- Interactive Streamlit dashboard.
- Offline execution of the reference-assisted pipeline.
- Proposed location and dimension verification architecture.

## Final verification

| Measurement | Result |
|---|---|
| Python tests | 325 passed |
| JavaScript tests | 4 passed |
| Total automated tests | 329 passed |
| Python test runtime | 224.04 seconds |
| Manual dashboard checks | 10/10 passed |
| Protected baseline files | 19/19 verified |
| Dependency environments | 2/2 passed |
| Reference component records | 96/96 reproduced |

## Reference-assisted inspection results

The reference-assisted pipeline processes the original
reference photograph, target photograph, CAD stencil
and component mapping directly.

It does not require cached neural network predictions
or paid inference APIs.

| Variant | Significant change | Alignment-sensitive | Limited change | No change detected | Insufficient evidence | Not assessable |
|---|---:|---:|---:|---:|---:|---:|
| TestImage | 2 | 0 | 4 | 9 | 14 | 3 |
| TestImage2 | 2 | 0 | 5 | 8 | 14 | 3 |
| TestImage3 | 1 | 1 | 3 | 10 | 14 | 3 |
| Total | 5 | 1 | 12 | 27 | 42 | 9 |

The principal affected component IDs were:

- TestImage: 24 and 10.
- TestImage2: 24 and 10.
- TestImage3: 25, with alignment-sensitive evidence
  for component 7.

## Reference inspection performance

| Variant | Runtime | Changed pixels |
|---|---:|---:|
| TestImage | 10.725 s | 56,506 |
| TestImage2 | 7.391 s | 62,517 |
| TestImage3 | 6.746 s | 25,452 |

Total inspection runtime: 24.862 seconds.

Mean inspection runtime: 8.287 seconds.

Each inspection evaluated 57 translation hypotheses.

These timings exclude subsequent visualization
and dashboard rendering.

## CAD-only recognition experiments

Grounding DINO improved mounting-site localization
on the reviewed development subset.

The mean localization error across five verified
sites decreased from 104.06 pixels using identity
alignment to 18.22 pixels using guarded association.

Stable occupancy evidence agreed with the expected
occupancy of six reviewed development sites.

Occupancy does not establish exact component identity.

The final CAD-only recognition policy retained
138 uncertain component records and 22
not-assessable records.

The original definitive component classification
acceptance gate was not met.

## Limitations

- Reference-assisted inspection requires a compatible
  reference photograph.
- The reference-assisted mode is restricted to the
  three supplied dataset variants in the dashboard.
- CAD alignment remains provisional.
- Exact pixel correspondence is a development guard,
  not a general registration solution.
- Anomaly thresholds were developed using the
  supplied examples and lack independent validation.
- Visual changes do not establish physical absence.
- No detected change does not establish presence.
- Disconnected stencil regions and nested hardware
  remain challenging.
- The final refined overlays have not received a
  separate complete visual acceptance review.
- General CAD-only component presence recognition
  remains unresolved.
- Problem Statement 2 is an architectural proposal,
  not an implemented measurement system.

## Conclusion

The project demonstrates a reproducible inspection
pipeline, experimental localization and occupancy
analysis, reference-assisted anomaly detection,
structured reporting and an interactive dashboard.

The original CAD-only presence classification
requirement remains partially fulfilled.
The system intentionally preserves uncertain
decisions rather than asserting unsupported
component presence or absence.
