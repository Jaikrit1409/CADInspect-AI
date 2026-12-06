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

The execution inputs are present in the development workspace. A portable asset ZIP has not been produced. A recipient needs the original dataset and the saved preparation files before running a fresh clone.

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
