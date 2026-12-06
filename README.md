# CADInspect AI

CADInspect AI is a VizExperts AI Developer Intern assignment project. Its objective is to compare photographs of physical assemblies with CAD references and determine which expected components are present or absent. The assignment uses CAD images, stencil masks and component mappings as inspection references.

Step 1 inventoried the supplied data and assessed feasibility. Step 2 provides a dataset manifest, image loading and validation. Step 3 extracts native-resolution CAD component references. Step 4 compares CAD-to-photo registrations and projects expected CAD masks when quality gates pass. Step 5 adds provisional classical vision evidence, local search and same-view appearance change maps. The supplied photos currently yield uncertain or not-assessable component results.

## Repository structure

| Path | Purpose |
| --- | --- |
| `cadinspect/` | Typed records, manifest parsing, image I/O and dataset validation |
| `configs/` | Asset paths, variant associations, manual landmarks and classical CV settings |
| `data/raw/` | Local supplied dataset, ignored by Git |
| `docs/` | Dataset analysis and component extraction documentation |
| `reports/` | Generated reports, including the preserved Step 1 inventory. Ignored by Git. |
| `scripts/` | Dataset inventory, validation, component extraction, registration and inspection commands |
| `outputs/` | Generated CAD references, registration diagnostics and provisional inspection evidence, ignored by Git |
| `tests/` | Synthetic tests and an integration test that runs when the raw dataset is available |

## Environment setup

The dependency versions were verified with 64-bit Python 3.13. Run the commands from the project root. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip check
```

On macOS or Linux, use `.venv/bin/python` as the virtual environment interpreter. Install `requirements.txt` for runtime only. Headless OpenCV is included for the assignment's computer vision environment. Pillow is used for image I/O to retain RGB and RGBA channel order. SciPy is a development dependency for the preserved Step 1 script's connected-region statistics.

## Dataset placement

Place the supplied `AI_sample_CAD/` directory in `data/raw/`, preserving its `TestCase2/` subdirectory and original filenames. If the files are stored elsewhere, pass `--dataset-root` pointing to the directory that contains `AI_sample_CAD/`. The manifest's default root is relative to the manifest file. Individual asset paths are relative to that root.

The `TestCase2` mapping is keyed by `0000_00.bmp`, while the supplied mask is `Mask_00_00.bmp`. The manifest explicitly authorizes that one key for the configured BMP and records why. All three photo-only variants are linked to the first group based on their shared framing and localized pixel differences. The association identifies a reference assembly and does not label part presence.

## Validate and test

```powershell
.\.venv\Scripts\python.exe scripts/validate_dataset.py --manifest configs/dataset_manifest.json --dataset-root data/raw --output reports/dataset_validation.json
.\.venv\Scripts\python.exe -m pytest -q
```

All CLI options are optional. By default the validator uses the checked-in manifest and its configured root. It prints separate errors and warnings and exits with status 1 for validation errors. The optional JSON report contains per-asset metadata, component definitions and mask pixel counts. The original Step 1 inventory can be regenerated using `scripts/analyze_dataset.py` from the same environment.

Python callers can use `Dataset.from_manifest(Path("configs/dataset_manifest.json"))`, traverse `dataset.manifest.assemblies` or `dataset.manifest.variants`, and request individual images with `load_sample_image` or `load_variant_image`. Images are uint8 arrays in height × width × channel order. Mask IDs are in the red channel, with 0 reserved for background.

## Extract CAD component references

```powershell
.\.venv\Scripts\python.exe scripts/extract_components.py --assembly all --output-dir outputs/components
```

Each assembly directory contains a full component index, native-resolution CAD and binary mask crops, and four visualization PNGs. Use `--assembly TestCase2` for a single assembly, `--padding-pixels` or `--padding-fraction` to adjust context, and `--help` for all options. Coordinate conventions, artifact details and verification commands are in [the component extraction guide](docs/component_extraction.md).

## Register CAD to a photograph

```powershell
.\.venv\Scripts\python.exe scripts/register_images.py --assembly AI_sample_CAD --landmarks configs/landmarks/AI_sample_CAD.json --write-masks
```

The default compares identity, SIFT and ORB and includes manual registration when landmarks are supplied. An accepted transform yields projected expected regions. See [the image registration guide](docs/image_registration.md) for the landmark workflow, provisional gates and measured results.

## Run the classical CV baseline

```powershell
.\.venv\Scripts\python.exe scripts/inspect_components.py --all --compare-variants
```

The command writes per-photo evidence, provisional decisions, overlays and native crop pairs under `outputs/inspection_cv/`. Use `--photo TestImage2` or `--assembly TestCase2` to select a subset. The [classical CV guide](docs/classical_cv_baseline.md) documents the model comparison, settings and results.

## Optional local AI pilot

```powershell
.\.venv\Scripts\python.exe scripts/inspect_components_ai.py --check
.\.venv\Scripts\python.exe scripts/inspect_components_ai.py --pilot
```

The bounded pilot uses the installed local Qwen3-VL vision model and existing CV crop pairs. It exports separate AI observations, failures and a blank human annotation template. See the [local Ollama guide](docs/ollama_integration.md) for configuration, results and limitations. The CV workflow works without Ollama.

## Visualize saved inspection results

```powershell
.\.venv\Scripts\python.exe scripts/visualize_inspection.py --all
.\.venv\Scripts\python.exe scripts/visualize_inspection.py --case TestCase2 --opacity 0.5 --no-labels --output-dir outputs/step8_testcase2
```

The command reads the frozen Step 7D.3 inspection and saved projection masks. It uses the core Python environment and produces native-resolution overlays, legends, a reduced-resolution contact sheet, and a manifest with counts and hashes. See the [inspection visualization guide](docs/inspection_visualization.md) for the output layout and how to interpret the markings.

## Generate inspection reports

```powershell
.\.venv\Scripts\python.exe scripts/generate_inspection_reports.py
```

The command verifies the frozen inspection and Step 8 visualizations, then writes case JSON reports, dataset totals, a manifest, and a human-readable summary to `outputs/step9/`. See the [reporting guide](docs/inspection_reporting.md) for the schema and conclusion rules.

## Evaluate and benchmark

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_inspection.py --repetitions 3
```

The command consolidates the frozen development evaluation and measures the CPU workflow in isolated run directories under `outputs/step10/`. See the [evaluation and benchmarking guide](docs/evaluation_and_benchmarking.md) for the comparison denominators, reused inputs, and reproduction commands.

## Open the local dashboard

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open [the local dashboard](http://127.0.0.1:8501) to browse saved cases, images, component evidence, and evaluation results. See the [dashboard guide](docs/dashboard.md) for artifact dependencies, native-image access, and troubleshooting.

Use **Run inspection** to execute the configured five-case batch in an isolated workspace or validate custom inputs. The [application integration guide](docs/application_integration.md) lists the required inputs, reused preparation, and generated outputs.

## Problem Statement 2 architecture

The [location and dimensional verification design](docs/problem_statement_2.md) defines pixel-space and calibrated metric-space verification, evidence and uncertainty requirements, a proposed measurement report, and a validation roadmap. The current dataset supports pixel diagnostics. Physical measurements require qualified calibration and geometry.

[System architecture](docs/architecture/ps2_system_architecture.svg) · [Camera and coordinates](docs/architecture/ps2_coordinate_systems.svg) · [Verification branches](docs/architecture/ps2_verification_workflow.svg) · [Application integration](docs/architecture/ps2_application_integration.svg)

## Current limitations

Matching dimensions do not establish registration. Zero-area records stay in the component catalog and carry no physical absence claim. The dataset contains no per-photo presence or absence ground truth. Approximate alignment and appearance change evidence do not establish part-level accuracy. Variants have no dedicated CAD assets or part-level labels. The dataset offers two complete reference groups, with substantial mask fragmentation documented in the Step 1 report.
