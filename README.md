# CADInspect AI

CADInspect AI is a local visual inspection application for the VizExperts AI Developer Intern assignment. It compares photographs of physical assemblies with CAD references, preserves the evidence behind component decisions, and presents the results in a Streamlit dashboard.

## Assignment scope

| Problem statement | Delivery |
| --- | --- |
| **1. Component presence and absence** | A CPU pipeline for the configured dataset, native overlays, versioned reports, a dashboard, and development evaluation. The frozen results contain only unresolved decisions. |
| **2. Component location and physical dimensions** | A design for calibration, metric registration, dimensional measurement, uncertainty, and tolerance decisions. The [architecture proposal](docs/problem_statement_2.md) follows the supplied problem description. Physical verification is proposed. |

[Submission guide](SUBMISSION.md) · [Dashboard guide](docs/dashboard.md) · [Application integration](docs/application_integration.md)

## Implemented features and architecture

The pipeline validates the dataset and extracts exact stencil geometry, including disconnected regions. Global registration and classical matching prepare expected photograph geometry. Guarded stencil initialization and local structural evidence feed the corrected hybrid decisions. The application renders native-resolution overlays, writes structured reports, and lets reviewers browse cases, filter components, inspect crops and evidence, and download the original artifacts.

**Execution flow:** dataset validation → CAD extraction → global registration and classical preparation → guarded stencil preparation → corrected hybrid inspection → visualization → reporting. Each execution writes to a unique folder under `outputs/runs/`. The dashboard loads the selected run or the saved checkpoint. Custom uploads have a separate validation workflow.

**Stack:** Python 3.13, NumPy, headless OpenCV, Pillow, Streamlit, JSON Schema, pytest, and Node.js for annotation-tool tests. The supported execution runs on CPU without Ollama, DINOv2 inference, or GPU availability.

| Path | Purpose |
| --- | --- |
| `cadinspect/` | Inspection, reporting, evaluation, and isolated execution |
| `configs/` | Dataset manifest, landmarks, inspection settings, and report schema |
| `scripts/` | Stage commands and evaluation tools |
| `dashboard/` | Streamlit application and artifact views |
| `tools/annotation/` | Browser annotation tooling |
| `tests/` | Python regression and JavaScript annotation geometry tests |
| `docs/` | Technical guides and PS2 diagrams |

## Installation and data

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip check
```

Use Python 3.13. On macOS or Linux use `.venv/bin/python`. For application use alone, install `requirements.txt`.

Restore the 11 original dataset files under `data/raw/`, the dataset fingerprint inventory, and the saved preparation inputs at their original paths. The input bundle includes the review index and its five indexed images, automatic local predictions, and compatible-reference selections. These files are ignored by Git. See the [exact fresh-clone asset list](SUBMISSION.md#fresh-clone-assets).

## Launch and execute

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open [127.0.0.1:8501](http://127.0.0.1:8501). To execute the supported batch, open **Run inspection**, validate the inputs, and start the run. Select the completed run under **Results source** to browse its outputs. To execute the same batch from a terminal:

```powershell
.\.venv\Scripts\python.exe -m cadinspect.pipeline_runner
```

The runner processes all five configured photographs together and reuses the disclosed dataset-specific preparation. Saved checkpoint browsing also requires the corresponding Step 8–10 artifacts. [Application integration guide](docs/application_integration.md)

## JSON reports

Each version 1 case report identifies source assets and native dimensions, four status counts, an overall conclusion, and component records with rationale, expected geometry, observed evidence if available, validity, and provenance. It references the saved overlays and records unavailable measurements as JSON `null`. The report keeps confirmed missing, uncertain, and not-assessable components in separate lists. An empty confirmed-missing list leaves unresolved components unresolved. [JSON schema](configs/inspection_report_schema.json) · [Reporting guide](docs/inspection_reporting.md)

## Verified results

| Measurement | Result |
| --- | --- |
| Frozen inspection scope | Five photographs and 160 component-image records |
| Component decisions | 138 `UNCERTAIN`, 22 `NOT_ASSESSABLE`, zero definitive presence or absence predictions |
| Case conclusions | Five `INCONCLUSIVE` |
| Guarded localization | 77.44% reduction in mean error relative to identity on the same five reviewed development sites |
| Occupancy diagnostic | Agreement on five of six definitive development proxies |
| CPU benchmark | 178.48 s median end-to-end and 824.94 MiB largest child-process peak |
| Application integration run | 215.20 s |
| Regression suites | 280 Python tests and four JavaScript tests passed |

The occupancy comparison uses reviewed labels as site-occupancy proxies. Component identity produced zero definitive decisions, so its decided-only accuracy, precision, and recall are undefined. Reviewed examples were used during development and give no independent generalization estimate. The CPU benchmark reused upstream preparation. [Evaluation and benchmark methodology](docs/evaluation_and_benchmarking.md)

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
node tests/test_annotation_geometry.mjs
```

Some integration tests use saved local artifacts when those files are available.

## Limitations and future work

- Execution is tied to the supplied dataset, its landmarks, and saved preparation. Custom uploads support input validation. Arbitrary-image classification remains outside the supported workflow.
- CAD projections describe expected geometry. Candidate evidence is tentative, and occlusion and component identity can remain unresolved.
- The dataset supports pixel diagnostics. Physical verification requires traceable calibration and scale, CAD nominals, datums, engineering tolerances, and qualified feature observations.
- Future work starts with independent acquisition and calibrated planar fixtures, then validated observed segmentation and physical measurements. The PS2 roadmap extends to calibrated 3D, multi-view inspection, and industrial validation.

[Dataset analysis](docs/dataset_analysis.md) · [Registration](docs/image_registration.md) · [Frozen hybrid inspection](docs/hybrid_inspection.md) · [Visualization](docs/inspection_visualization.md) · [PS2 architecture](docs/problem_statement_2.md)

---

## Final development checkpoint

CADInspect AI provides two inspection modes:

- **CAD-only inspection:** CAD-conditioned localization,
  structural analysis and conservative component decisions.
- **Reference-assisted inspection:** Experimental visual
  anomaly detection using a compatible reference photograph.

### Final verification

- 325 Python tests passed.
- 4 JavaScript tests passed.
- 10 manual dashboard acceptance checks passed.
- 19 protected baseline files verified.
- 96 reference-assisted component records reproduced.
- Both Python dependency environments passed validation.

### Dashboard

Launch the dashboard from the repository root using:

    .venv/Scripts/python.exe -m streamlit run dashboard/app.py

Select the inspection mode using the sidebar.

Reference-assisted inspection supports the three supplied
photograph variants, fresh execution, annotated images,
component filtering and downloadable JSON reports.

### Results and limitations

See [Final technical results](docs/final_results.md).

The reference-assisted prototype identified five significant
component-associated visual changes and one alignment-sensitive
change across 96 component records.

These results do not establish physical component absence.
General CAD-only presence classification remains unresolved.
