# Local inspection dashboard

The Streamlit dashboard opens CADInspect AI results on your computer. It browses saved or generated artifacts and can run the supported five-case dataset inspection. See the [application integration guide](application_integration.md) for execution, reused inputs, and failure recovery.

## Launch

From the repository root in PowerShell, install the project requirements in the primary environment and start the server on loopback.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open [the local dashboard](http://127.0.0.1:8501). The core virtual environment supports the dashboard without a model service or GPU. Keep the terminal open while you browse, and press Ctrl+C to stop the server.

## Workflow

1. Select a dataset case in the sidebar. **Overview** shows its native dimensions, status totals, conclusion, and annotated image pair. The current dataset has five inconclusive cases. Zero confirmed absences can coexist with unresolved components.
2. Open **Visual inspection** to switch between annotated and original pairs, open both legends, or download the displayed images at native resolution. Choose a component to inspect its CAD, expected photo, and any saved observed candidate crops. Photo outlines show projections and the separate cross marks tentative structural evidence.
3. Open **Components** to search by name, ID, or stencil and filter by status or family. Inspect one component's decision and available crop, occupancy, identity, ambiguity, validity, local comparison measurements, and provenance. Unavailable evidence is identified explicitly. Zero-area components stay listed as `NOT_ASSESSABLE` with their saved rationale.
4. Open **Evaluation** for verified-site coverage, paired localization comparisons, recognition and occupancy diagnostics, experimental measurements, and CPU timings. The reviewed samples are development-only. Undefined metrics display as unavailable. Benchmark preparation reuse is listed with its recorded hashes.
5. Open **Downloads** to save the selected case and dataset JSON, human-readable summaries, and annotated images. The download buttons serve the saved file bytes.
6. Open **Run inspection** to validate and execute the supported dataset or validate custom files. After a successful run, select it under **Results source** to browse the generated artifacts.

## Architecture and inputs

`dashboard/app.py` configures the Streamlit shell, case selection, navigation, and availability indicators. `dashboard/artifacts.py` resolves workspace-relative paths, reconciles the case with the dataset report using the Step 9 validator, checks image dimensions, and extracts in-memory native crops. `dashboard/views.py` presents the saved status and evidence. `.streamlit/config.toml` defines the local dark theme and disables usage statistics.

The dashboard discovers cases from `outputs/step9/dataset_report.json`. Case reports provide the source references to `data/raw/` and the saved Step 8 overlays and legends. Evaluation reads the six deliverables in `outputs/step10/`. The benchmark run directories are unnecessary for viewing the saved summaries.

## Limitations and troubleshooting

Image previews scale to fit the browser while preserving aspect ratio. Use the native-image download or component crops for small details. Crops preserve native pixels in memory and can still be scaled for display. Expected projection bounds can contain substantial context when the original stencil is fragmented. Native image downloads preserve the entire original or annotated image.

If the case selector is empty, verify that the Step 9 dataset index and its case JSON files exist in the documented folders. The dashboard accepts version 1 reports and flags unsupported versions or count mismatches. If an image or evaluation file is missing, check the saved relative reference and restore that artifact. Sections display the available data when optional evidence is missing. If the server port is busy, specify a free loopback port and open the corresponding URL. Run the launch command from the project root to apply the theme.

The [dashboard tests](../tests/test_dashboard.py) cover artifact loading, status reconciliation, filtering, saved image dimensions, byte-preserving downloads, and AppTest interactions. Real-data smoke checks run when the saved reports are available.
