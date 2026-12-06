# Evaluation and benchmarking

Step 10 evaluates saved component decisions and localization estimates on reviewed development examples. It also times the existing CPU application commands in isolated workspaces. The reviewed sites were used during development and provide no independent generalization estimate.

## Reproduce

Run from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_inspection.py --repetitions 3 --time-budget-seconds 900
.\.venv\Scripts\python.exe scripts/benchmark_inspection.py --reuse-performance
```

The first command runs one initial benchmark and up to three measured repetitions. A lower repetition count or time budget limits the run. The second command rebuilds the evaluation and summary from the existing performance file. Use `--output-dir` to select a fresh output location. Each benchmark run has a unique directory beneath `outputs/step10/runs/` and keeps its own logs and generated stage artifacts.

## Localization

The five verified development centers from the reviewed annotation export define the coverage denominator. An error is the Euclidean distance in native photograph pixels from a saved estimate to the verified center. Identity and global registration use the corresponding saved union-box midpoints. Classical CV uses the best candidate even where the earlier diagnostic flagged ambiguity. DINOv2 contributes only a saved supported displacement. Local registration contributes accepted estimates. Guarded stencil initialization and the recovered structural candidate use the frozen corrected hybrid record.

The method summaries describe each method's available estimates. Paired comparisons use only shared component IDs and show the baseline and candidate mean, median, and maximum on that intersection. Percentage improvement is the reduction in the paired mean divided by the paired baseline mean. It is unavailable for a zero baseline or an empty intersection. Human-center diagnostic probes stay separate. Verified observed boxes are unavailable, so bounding-box IoU is null.

On the five paired sites the guarded mean fell from 104.06 to 23.47 px, a 77.44% reduction. The one recovered structural candidate, `TestCase2--031`, was 14.83 px from the verified point versus 28.25 px for its guarded initialization. This one-site comparison describes the saved candidate, whose component decision stayed `UNCERTAIN`.

## Recognition

The eight reviewed classifications contain six definitive labels and two uncertain labels. The corrected component pipeline abstained on all six definitive labels. Coverage is 0/6 and the decided-only accuracy, precision, and recall are null. `PRESENT` is the positive class. Committed wrong positive or negative decisions contribute to false positives or false negatives. `UNCERTAIN`, `NOT_ASSESSABLE`, and missing decisions on definitive labels contribute to abstentions instead. Unreviewed cases are outside the denominator.

For the occupancy diagnostic, reviewed component presence is used as a proxy for `OCCUPIED` and absence as a proxy for `EMPTY`. Occupancy agreed with five of six definitive proxies and abstained on one. It establishes neither exact component identity nor separately annotated occupancy ground truth.

The experimental comparison includes the classical baseline, Qwen, DINOv2, structural extraction, mounting fusion, local registration, both human-center experiments, guarded localization, and the corrected hybrid. Each entry specifies its task, sample unit, conditions, measurements, and source hashes. Different tasks, denominators, and annotation assistance preclude an accuracy ranking. Qwen and DINOv2 results are archival.

## CPU benchmark conditions

The benchmark runs these stages serially.

1. Dataset validation with a fresh JSON report.
2. CAD component extraction with default exports.
3. Global registration for five photos using checked-in landmarks, classical inspection with variant comparison, and guarded stencil preparation.
4. Corrected hybrid prediction with saved compatible-reference selection enabled.
5. Native visualization generation.
6. Structured report generation.

This exercises all six application stages with regenerated preparation and explicitly reused upstream inputs. The run seeds the saved automatic Step 7C local predictions, the annotation-free review index and its indexed photograph assets, and the saved compatible-reference selections. Their hashes are recorded per run. The reviewed annotations and frozen predictions are not copied into the execution directory. The benchmark only reads the frozen predictions outside that directory to reconcile the isolated record inventory and count final-status differences. A raw-only run that rebuilds upstream artifacts was outside this measurement.

The benchmark uses CPython 3.13.0 on Windows 11 with an Intel Core i5-11400H, 12 logical CPUs and about 15.75 GiB usable RAM. The performance JSON records the exact software and hardware fields. The benchmark invokes the existing commands as Python modules. This bypasses a missing import in the old direct-script guarded stencil entry point without changing that script or its logic.

Each run starts in a fresh output workspace and the operating-system file cache is left intact. End-to-end time starts after copying inputs and includes serial command wall time and benchmark bookkeeping through report generation. Stage time includes child interpreter startup. Per-case timings are available for global registration, classical preparation, and visualization. The other commands are batch stages without case timers. Throughput is component-image records divided by end-to-end seconds. Peak memory is the largest single child process working-set peak. Artifact counts and sizes cover newly generated or changed stage outputs and exclude copied inputs and logs. No GPU acceleration is attributed to these runs.

The initial run took 237.06 s. The three measured repetitions took 228.25, 178.48, and 176.80 s, for a median of 178.48 s and 0.896 component-image records per second. The largest child working-set peak was 824.94 MiB. Each run produced 1,052 stage artifacts totaling about 428.4 MiB. All isolated inspections matched the frozen record inventory and evidence after excluding the recorded classical feature and search timers.

## Outputs

```text
outputs/step10/
  evaluation_summary.json
  localization_comparison.json
  recognition_evaluation.json
  experimental_comparison.json
  performance_benchmark.json
  benchmark_summary.md
  runs/
```

Evaluation files are deterministic for the same inputs. Benchmark measurements vary with system load and cache state. The performance file records individual repetitions, measured medians, skipped repetitions and their reasons, input hashes, case timings, and per-stage output sizes.
