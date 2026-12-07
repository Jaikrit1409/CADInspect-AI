# CADInspect AI submission

## Deliverable mapping

| Assignment deliverable | Implementation and evidence |
| --- | --- |
| PS1 dataset and CAD references | [Dataset manifest](configs/dataset_manifest.json), [dataset analysis](docs/dataset_analysis.md), and [stencil extraction](docs/component_extraction.md) |
| PS1 registration, localization and decisions | [Registration](docs/image_registration.md), [guarded localization](docs/dominant_stencil_localization.md), and [corrected hybrid inspection](docs/hybrid_inspection.md) |
| PS1 overlays and structured reports | [Visualization guide](docs/inspection_visualization.md), [reporting guide](docs/inspection_reporting.md), and [case JSON schema](configs/inspection_report_schema.json) |
| PS1 evaluation, performance and application | [Evaluation methodology](docs/evaluation_and_benchmarking.md), [dashboard](docs/dashboard.md), and [isolated execution](docs/application_integration.md) |
| PS2 location and dimensional verification architecture | [Design](docs/problem_statement_2.md), [system](docs/architecture/ps2_system_architecture.svg), [coordinates](docs/architecture/ps2_coordinate_systems.svg), [verification](docs/architecture/ps2_verification_workflow.svg), and [integration](docs/architecture/ps2_application_integration.svg) |
| PS2 proposed reporting | [Proposed schema](docs/architecture/ps2_measurement_report.schema.json) and [synthetic examples](docs/architecture/ps2_measurement_report.examples.json) |

PS1 implements the supported CPU workflow, evidence overlays, reports, evaluation, and dashboard browsing and execution. PS2 is an architecture deliverable. The original assignment wording was unavailable locally, as documented in the PS2 design.

## Fresh-clone assets

[Git ignore rules](.gitignore) exclude `data/raw/`, `reports/`, and `outputs/`. A source clone needs the following **20 files** restored at repository-relative paths to execute the supported inspection. The inventory expects exact original dataset bytes.

| Location | Required files |
| --- | --- |
| `data/raw/AI_sample_CAD/` | `BG_00.png`, `FG_00.png`, `Mask_00_00.bmp`, `0000.json`, `BG_00_TestImage.png`, `BG_00_TestImage2.png`, `BG_00_TestImage3.png` |
| `data/raw/AI_sample_CAD/TestCase2/` | `BG_00.png`, `FG_00.png`, `Mask_00_00.bmp`, `0000.json` |
| `reports/` | `dataset_inventory.json` |
| `outputs/step7c/annotation/` | `review_index.json` |
| `outputs/step7c/annotation/assets/` | `AI_sample_CAD.png`, `AI_sample_CAD__TestImage.png`, `AI_sample_CAD__TestImage2.png`, `AI_sample_CAD__TestImage3.png`, `TestCase2.png` |
| Other saved preparation | `outputs/step7c/local_registration/automatic_predictions.json`, `outputs/step7d/hardware_matching/reference_selection.json` |

The manifest, landmarks, and settings are tracked. Execution regenerates registration, classical and guarded preparation, hybrid predictions, visualizations, and reports in an isolated workspace. Frozen predictions and reviewed annotations are unnecessary for execution. If the frozen inspection is available locally, the runner compares it with the generated inspection after execution.

**Portable handoff.** Distribute the source at the submission revision with a separate, access-controlled ZIP containing the approved 20 files, preserving their relative paths. Include a SHA-256 manifest and the source revision with the ZIP. Recipients can extract it at the clone root and verify the hashes before running. Obtain permission to distribute the supplied data. A separate optional results ZIP can carry the verified Step 8, Step 9, and Step 10 directories with their original paths and hashes for checkpoint browsing. Keep both ZIPs, datasets, virtual environments, weights, and generated outputs outside Git.

The execution inputs have been packaged in `CADInspect_Execution_Assets.zip` (64.65 MiB), containing 20 required files and a SHA-256 manifest. The archive has been successfully restored and verified in a fresh local clone. Distribution remains subject to dataset authorization.

## Reproduce

From the repository root in PowerShell after restoring the execution inputs:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
node tests/test_annotation_geometry.mjs
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Use **Run inspection** in the [local dashboard](http://127.0.0.1:8501), or run the same workflow from a separate terminal:

```powershell
.\.venv\Scripts\python.exe -m cadinspect.pipeline_runner
```

## Key output locations

| Location | Contents |
| --- | --- |
| `outputs/step7d/hybrid_corrected/inspection.json` | Frozen presence inspection used for the reported results |
| `outputs/step8/` | Native CAD and photograph overlays, legends, contact sheet, and visualization manifest |
| `outputs/step9/` | Five case reports, dataset report, report manifest, and inspection summary |
| `outputs/step10/` | Evaluation summary, localization and recognition comparisons, experiments, CPU benchmark, and readable benchmark summary |
| `outputs/runs/<run_id>/` | Execution manifest, logs, and generated outputs under the run's own `outputs/` tree |

## Evaluation and limitations

Across five photographs, the frozen inspection has 160 component-image records. There are 138 `UNCERTAIN`, 22 `NOT_ASSESSABLE`, zero definitive presence or absence predictions, and five `INCONCLUSIVE` case reports. Guarded localization reduced mean error by 77.44% on five paired reviewed development sites. The occupancy diagnostic agreed with five of six definitive review proxies. These proxy results describe site occupancy. Component identity accuracy remains undefined because there were zero definitive component decisions.

The CPU benchmark median was 178.48 seconds, with a largest child-process peak of 824.94 MiB. The one application integration run took 215.20 seconds. Both use dataset-specific preparation. The recorded regression result is 280 Python and four JavaScript tests passed.

Independent detection generalization and metric measurement accuracy remain unverified. Custom uploads support structural input validation. The physical measurement architecture requires calibrated acquisition, datum geometry, nominal dimensions, tolerances, and qualified observations. [Evaluation methodology](docs/evaluation_and_benchmarking.md) · [PS2 design and roadmap](docs/problem_statement_2.md)

## Final reproducibility verification

Verified on December 6, 2026, using a separate local Git clone
and an independently created Python 3.13.0 virtual environment.

Source revision tested:
`7c08bcad20668f561cf172d1fa1b42c06d4232c1`

### Verification results

| Check | Result |
|---|---|
| Python regression tests | 280 passed |
| JavaScript geometry tests | 4 passed |
| Original dataset integrity | 11/11 SHA-256 and size matches |
| Restored execution assets | 20/20 SHA-256 and size matches |
| Dependency verification | No broken requirements |
| Dataset validation | 0 errors, 4 documented warnings |
| Fresh-clone pipeline | 7/7 stages succeeded |
| Pipeline runtime | 213.44 seconds |
| Pipeline exit code | 0 |
| Component records | 160 |
| Non-timing inspection evidence | Exact match |
| Case report schema validation | 5/5 passed |
| Visualization artifacts | 22 |
| Reporting artifacts | 8 |
| Total generated output files | 1052 |

Fresh-clone run ID:
`2f13b25ab1d54a9ba2dc9713f22a371f`

The inspection JSON files differ only in the classical matching
feature_seconds and search_seconds execution timing fields.
All remaining inspection data matches exactly.

### Portable archives

- CADInspect_Execution_Assets.zip: 64.65 MiB, 20 execution
  files and one manifest.
- CADInspect_Demo_Results.zip: 45.72 MiB, 36 result files
  and one manifest.

Both archives passed internal integrity and SHA-256 verification.
Intermediate benchmark workspaces are excluded.

The execution archive was restored successfully into a fresh clone.
The pipeline ran without frozen final inspection predictions,
reviewed annotations, downloaded AI models, or the original
virtual environment.

The execution still requires the packaged preparation artifacts
and checked-in configuration and landmarks. Raw-data-only
reproduction has not been established.

Dataset and derived-image archives must remain access-controlled
and must not be publicly redistributed without authorization.

### Functional acceptance limitation

The reproduced inspection contains:

- PRESENT: 0
- ABSENT: 0
- UNCERTAIN: 138
- NOT_ASSESSABLE: 22

All five photo cases remain INCONCLUSIVE.
Overall similarity is unavailable.

Successful engineering reproduction does not establish reliable
component presence or absence detection. The core recognition
requirement remains unresolved.

Problem Statement 2 is delivered as an architecture proposal,
not an implemented dimensional measurement system.

---

## Final development checkpoint

The final implementation includes two inspection modes:

- **CAD-only inspection:** CAD-conditioned localization,
  structural analysis and conservative component decisions.
- **Reference-assisted inspection:** Experimental visual
  anomaly detection using a compatible reference photograph.

### Final verification

- 325 Python tests passed.
- 4 JavaScript tests passed.
- 10 manual dashboard acceptance checks passed.
- All 19 protected baseline files verified.
- All 96 reference-assisted component records reproduced.
- Both Python dependency environments passed validation.

### Launch the dashboard

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py --server.address 127.0.0.1 --server.port 8501

## 5. Update the submission documentation

```powershell
@'

## Final experimental extension

The final development branch adds Grounding DINO
localization experiments and a standalone
reference-assisted anomaly inspection pipeline.

The reference-assisted pipeline is integrated into
the Streamlit dashboard and supports fresh execution,
visualization and downloadable JSON reports.

Final verification:

- 329 automated tests passed.
- 10/10 manual dashboard checks passed.
- 19/19 protected baseline hashes matched.
- 96/96 reference-assisted records reproduced.
- Both dependency environments passed validation.

Five significant visual anomalies and one
alignment-sensitive anomaly were identified across
the three supplied reference-compatible variants.

These are visual anomaly measurements, not confirmed
missing-component classifications.

The original CAD-only recognition acceptance gate
remains unmet. The reference-assisted extension is
an experimental complementary inspection capability.

Detailed results: docs/final_results.md.

The previously verified execution and demonstration
archives describe the protected engineering checkpoint.
Updated final-branch packaging is a separate step.

