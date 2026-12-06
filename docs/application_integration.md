# Application integration

The dashboard has three workflows. **Saved checkpoint** browses the frozen inspection. **Supported dataset inspection** runs the five configured photographs as one CPU batch. **Custom input validation** checks an uploaded CAD image, photograph, stencil and component mapping and ends after validation.

## Run the supported inspection

Start the [local dashboard](dashboard.md), open **Run inspection**, validate the supported inputs, and click **Start inspection**. The request runs synchronously and updates the displayed stage status after actual command transitions. A separate browser session can open the run history and refresh to inspect progress. On completion, refresh the results sources and select the executed run in the sidebar. The case selector, images, component evidence, and downloadable case reports use that run. The Evaluation section and its downloads continue to use the saved development evaluation.

For a terminal run using the same orchestration:

```powershell
.\.venv\Scripts\python.exe -m cadinspect.pipeline_runner
```

The default timeout is 300 seconds per stage. Pass `--stage-timeout` to change it for a terminal run. A workspace lock prevents simultaneous runs from reruns, browser sessions, or terminal invocations.

## Inputs and execution order

The supported batch checks the 11 original raw files against `reports/dataset_inventory.json`. It uses the two assemblies and three photo variants in `configs/dataset_manifest.json`, both checked-in landmark configurations, and the existing classical, local registration, and structural configurations.

The runner copies three saved preparation artifacts and the five native PNGs referenced by the index:

- `outputs/step7c/annotation/review_index.json` and its five indexed assets.
- `outputs/step7c/local_registration/automatic_predictions.json`.
- `outputs/step7d/hardware_matching/reference_selection.json`.

It records their SHA-256 fingerprints with the raw and configuration inputs. The run does not require Ollama, DINOv2 inference, GPU access, or reviewed annotations. It runs the existing commands in order using the primary interpreter and the isolated working directory.

1. Validate the configured dataset.
2. Extract CAD component references.
3. Register all five photographs and generate classical inspection preparation.
4. Generate guarded stencil preparation.
5. Generate corrected hybrid inspection records with saved reference selections enabled.
6. Render native visualization.
7. Generate structured reports and validate the generated inspection, report schemas, case totals, and artifact hashes.

The post-run comparison reads the frozen inspection from the parent workspace. It compares statuses and evidence separately from the two classical timing fields. All generated records come from the run's subprocesses.

The Step 12 smoke run executed all seven stages in 215.20 seconds and produced 160 inspection records, 22 visualization files, and eight report files. It matched the frozen statuses and non-timing evidence. Its largest child-process peak working set was about 824.6 MiB.

## Run workspace and failures

```text
outputs/runs/<run_id>/
  run_manifest.json
  logs/
  cadinspect/
  scripts/
  configs/
  data/raw/
  outputs/
    dataset_validation.json
    components/
    registration/
    inspection_cv/
    step7c/
    step7d/
    step8/
    step9/
```

The run manifest records the unique identifier, input fingerprints, stage timings and logs, output paths, and outcome. Generated results are offered in the case browser after successful verification. Failed and incomplete runs remain in the history for troubleshooting. Check the reported stage and its log, restore missing inputs where applicable, and start a new run. Interrupted runs can leave the workspace lock behind if the process terminates abruptly. Check that no dashboard or terminal inspection is still running before clearing the empty lock directory at `outputs/runs/.active`. Keep the run folder and logs when investigating a failure.

## Custom input validation

Use RGB or RGBA PNG/BMP images for the CAD and photograph, an RGB red-channel stencil with the same dimensions as the CAD, and a JSON mapping keyed by the stencil filename. The validator checks the image formats, stencil encoding, dimensions, mapping, and unmapped stencil IDs. It reports zero-area definitions. Uploads are validated in a temporary directory and discarded afterward. A clean validation result permits manual review of the files. Arbitrary-image classification needs compatible registration and preparation that this application does not establish.
