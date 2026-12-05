# Step 7D.1 dominant stencil localization

## Geometry trace before implementation

Extraction uses 8-connectivity and exports the complete raster mask, its exclusive bounding box and its pixel-weighted centroid, plus one box and pixel centroid per connected region. Global registration estimates an assembly-wide transform from image correspondences or landmarks. Projection warps the complete stencil with that transform and recomputes the union box and mask centroid on the photo grid. Classical CV translates the complete projected stencil. Its reported candidate center is the midpoint of the best translated box. Structural inspection uses the largest projected region's pixel centroid for hardware and the combined pixel centroid for other families. Step 7C.2 local registration instead initializes at the projected union-box midpoint and reports that anchor plus the accepted residual offset. The evaluator uses the union-box midpoint for identity and global, the best candidate-box midpoint for classical CV, and the expected CV box midpoint plus a supported displacement for DINOv2.

The two large identity errors both coincide with unusually wide combined boxes. TestCase2--028 has a union box midpoint of (888, 1312), while its 11,900-pixel largest region has a centroid near (1138, 1234) and holds 99.7% of the stencil area. AI_sample_CAD--024 has a union box midpoint of (2705, 892), while its area centroid is near (2806, 1026). These differences exist entirely on the CAD grid. Evaluation is needed to quantify residual mismatch after changing the center definition. The stencil alone cannot establish whether distant fragments are raster artifacts, genuine visibility fragments, or separate physical instances.


## Reproduction and candidate definitions

```powershell
.\.venv\Scripts\python.exe scripts/investigate_stencil_centers.py predict
.\.venv\Scripts\python.exe scripts/investigate_stencil_centers.py evaluate
```

The first command reads masks, extraction geometry, the review index, photo assets and saved registration artifacts. It writes predictions and overlays for all 24 indexed cases without reading the annotation export. The separate evaluation command reads those predictions and the reviewed centers. This is a development diagnostic. No algorithm was installed in the existing inspection pipeline.

- A uses the complete-mask box midpoint. Global A uses the saved projected raster union box and local A uses the saved Step 7C.2 result.
- B uses the area-weighted combined centroid.
- C and D use the largest region's box midpoint and pixel centroid, respectively.
- E uses the leading spatial cluster. Starting from the largest remaining region, groups admit neighbors within a box gap of 16% of seed diameter and a centroid distance of 85% of seed diameter. Cluster centers use area weighting. Washer clusters use an explicitly heuristic box-center proxy if the extents and fill are annulus-compatible. This does not verify an annulus.
- F returns the E center only when the leading cluster covers at least 60% of stencil area and no other cluster has at least 25% of the leader's area. Other plausible centers remain in the candidate list. C through F apply to the three hardware families only.

Global B–F transform the point through the saved global matrix. Local B–F rerun the Step 7C.2 bounded native refinement around the transformed point with dominant cluster scale and no DINO bonus. This is a compatibility experiment. The saved local A retains its original initialization and settings, so those deltas do not isolate center choice alone. Candidates excluded by the geometry gate stay unavailable. The report records the closest candidate to the annotation separately as an oracle for identity and global only.

The 64 component definitions include 51 visible and 13 zero-area definitions. Thirty-nine visible stencils are disconnected and 29 have more than one region at least a quarter of the largest region's area. Strategy F flags 27 visible hardware definitions as ambiguous. These geometry counts do not identify distinct physical instances.

## Verified development results

| Case | Identity A to F, px | Global A to F, px | Local A to F, px |
|---|---:|---:|---:|
| TestCase2--028 | 263.64 to 16.19 | 261.25 to 18.83 | 256.61 to abstain |
| AI_sample_CAD--024 | 173.36 to 18.01 | 188.47 to 23.02 | abstain to abstain |
| AI_sample_CAD--022 | 47.46 to 47.02 | 49.87 to 49.42 | abstain to 32.46 |
| TestCase2--031 | 28.04 to 28.25 | 17.73 to 18.04 | 17.33 to 17.65 |
| TestCase2--030 | 7.81 to 7.91 | 2.06 to 1.74 | 2.06 to abstain |

Identity F reduced the critical errors by 93.9% and 89.6%. Global F reduced them by 92.8% and 87.8%. Neither control regressed by more than 0.31 px under identity or global. Thus the explicit development conditions are supported for the pre-refinement center strategy. The submitted brief ends mid-bullet. No additional pass condition was presumed.

Nearly the same recovery with B shows that distant fragments distorted the box midpoint much more than they distorted the area centroid. Strategy F establishes a unique geometry-based hypothesis for the five development cases. It does not establish intended physical identity or eliminate residual image mismatch. Global projection slightly worsened the two critical F errors relative to identity. Local refinement did not consistently recover the remaining error. Local B reduced the error on TestCase2--028 to 12.42 px, while C through F abstained. No strategy establishes independent accuracy.

`outputs/step7d/dominant_stencil/region_inventory.json` records per-region geometry, outline compactness, distances to the largest region and maximum pairwise separation. `automatic_predictions.json` and `overlays/` contain prediction-blind candidate outputs. `evaluation.json` records all six strategies, native centers, error and improvement, normalized error using the original projected-box diagonal, ambiguity, coverage and paired statistics. Bounding-box IoU is unavailable.
