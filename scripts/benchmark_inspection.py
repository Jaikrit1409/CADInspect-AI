"""Consolidate frozen development evaluations and benchmark the isolated CPU workflow."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.image_io import write_artifact
from cadinspect.inspection_benchmark import STAGES, benchmark, compare_inspection_records, validate_benchmark_run
from cadinspect.inspection_evaluation import localization_evaluation, recognition_evaluation
from cadinspect.inspection_experiments import experimental_comparison, source_reference
from cadinspect.inspection_reporting import count_statuses


ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = "outputs/step7c/annotation/reviewed_annotations.json"
LOCALIZATION = "outputs/step7c/local_registration/evaluation.json"
PREDICTIONS = "outputs/step7d/hybrid_corrected/inspection.json"
HYBRID_EVALUATION = "outputs/step7d/hybrid_corrected/evaluation.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def evaluate(workspace):
    reviewed = read_json(workspace / ANNOTATIONS)["entries"]
    local = read_json(workspace / LOCALIZATION)
    frozen = read_json(workspace / PREDICTIONS)
    inputs = {path: source_reference(workspace, path)
              for path in (ANNOTATIONS, LOCALIZATION, PREDICTIONS, HYBRID_EVALUATION)}
    if local["annotation_sha256"] != inputs[ANNOTATIONS]["sha256"]:
        raise ValueError("Reviewed annotation hash disagrees with Step 7C.2")
    localization = localization_evaluation(reviewed, local["entries"], frozen["records"],
                                           sources=[inputs[path] for path in
                                                    (ANNOTATIONS, LOCALIZATION, PREDICTIONS)])
    recognition = recognition_evaluation(reviewed, frozen["records"],
                                         sources=[inputs[path] for path in
                                                  (ANNOTATIONS, PREDICTIONS, HYBRID_EVALUATION)])
    historical = read_json(workspace / HYBRID_EVALUATION)
    for key, current in (("cad_only", "component_identity"),
                         ("site_occupancy_diagnostic", "occupancy_diagnostic")):
        actual = recognition[current]
        for metric in ("reviewed_count", "correct_definitive", "incorrect_definitive",
                       "false_positives", "false_negatives", "abstentions", "definitive_coverage"):
            if actual[metric] != historical[key][metric]:
                raise ValueError(f"Recognition evaluation disagrees with frozen {key}.{metric}")
    experiments = experimental_comparison(workspace, localization, recognition)
    summary = {
        "schema_version": 1, "evaluation_scope": "Reviewed development subset only",
        "sources": list(inputs.values()),
        "reviewed_classifications": recognition["component_identity"]["reviewed_count"],
        "verified_localization_centers": localization["verified_count"],
        "frozen_record_count": len(frozen["records"]),
        "frozen_status_counts": count_statuses(frozen["records"]),
        "component_identity": recognition["component_identity"],
        "occupancy_diagnostic": recognition["occupancy_diagnostic"],
        "localization": localization["automatic_summary"],
        "experiment_count": len(experiments["experiments"]),
        "bbox_iou": None,
        "limitations": [
            "Reviewed examples were used during development and provide no independent generalization estimate.",
            "Occupancy and component identity are separate tasks. Unreviewed records provide no ground truth.",
            "Verified observed boxes are unavailable.",
        ],
        "artifacts": {
            "localization": "localization_comparison.json",
            "recognition": "recognition_evaluation.json",
            "experiments": "experimental_comparison.json",
            "performance": "performance_benchmark.json",
        },
    }
    return summary, localization, recognition, experiments


def performance_rollup(performance):
    runs = performance["runs"]
    if not runs:
        raise ValueError("No completed benchmark runs")
    for run in runs:
        validate_benchmark_run(run)
    measured = [run for run in runs if run["kind"] == "measured"]
    stages = {
        stage: {
            "initial_seconds": runs[0]["stages"][i]["runtime_seconds"],
            "measured_median_seconds": median([run["stages"][i]["runtime_seconds"] for run in measured])
            if measured else None,
        }
        for i, stage in enumerate(STAGES)
    }
    peak = max((run["peak_working_set_bytes"] for run in runs
                if run["peak_working_set_bytes"] is not None), default=None)
    case_timings = {}
    timing_fields = ("global_registration_wall_seconds", "classical_preparation_seconds",
                     "visualization_seconds")
    for run in measured:
        for case in run["cases"]:
            case_timings.setdefault(case["case_id"], []).append(case)
    per_case_medians = {
        case_id: {field: median(row[field] for row in rows) for field in timing_fields}
        for case_id, rows in sorted(case_timings.items())
    }
    return {
        "initial_seconds": runs[0]["end_to_end_seconds"],
        "measured_median_seconds": median([run["end_to_end_seconds"] for run in measured])
        if measured else None,
        "measured_median_component_image_records_per_second": median([
            run["component_image_records_per_second"] for run in measured
        ]) if measured else None,
        "max_peak_working_set_bytes": peak,
        "measured_repetitions": len(measured), "stage_runtime": stages,
        "per_case_measured_median_seconds": per_case_medians,
    }


def _number(value):
    return f"{value:.2f}" if value is not None else "Unavailable"


def render_summary(localization, recognition, experiments, performance):
    methods = localization["automatic_summary"]
    identity_pairs = {row["candidate_method"]: row for row in localization["paired_comparisons"]
                      if row["baseline_method"] == "identity"}
    lines = [
        "# Inspection evaluation and CPU benchmark", "",
        "The reviewed cases were used during development. Independent generalization is unmeasured.", "",
        "## Automatic localization", "",
        "| Method | Coverage | Mean px | Median px | Max px | Paired n vs. identity | Mean improvement |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, stats in methods.items():
        pair = identity_pairs.get(method, {})
        pct = pair.get("mean_improvement_percent")
        improvement = f"{pct:.2f}%" if pct is not None else "—"
        lines.append(f"| {method} | {stats['count']}/{stats['verified_denominator']} | "
                     f"{_number(stats['mean_px'])} | {_number(stats['median_px'])} | "
                     f"{_number(stats['maximum_px'])} | {pair.get('paired_count', '—')} | {improvement} |")
    lines.extend(("", "The comparison JSON gives the shared IDs and both summaries for each pair. "
                  "Human-center probes are listed separately. Bounding-box IoU is unavailable.", "",
                  "## Reviewed recognition", ""))
    component = recognition["component_identity"]
    occupancy = recognition["occupancy_diagnostic"]
    lines.extend((
        f"Among {component['reviewed_count']} reviewed classifications, "
        f"{component['reviewed_definitive']} were definitive and {component['reviewed_uncertain']} uncertain. "
        f"Component identity made {component['correct_definitive']} correct and "
        f"{component['incorrect_definitive']} incorrect definitive calls, with {component['abstentions']} "
        "abstentions on definitive reviews. The committed-decision FP and FN counts exclude abstentions.", "",
        f"Occupancy agreed on {occupancy['correct_definitive']}/{occupancy['reviewed_definitive']} definitive "
        f"review proxies and abstained on {occupancy['abstentions']}.", "",
        "## Saved experiments", "",
        "| Experiment | Sample | Task |", "| --- | --- | --- |",
    ))
    for row in experiments["experiments"]:
        size = row["sample_size"]
        lines.append(f"| {row['experiment']} | "
                     f"{size if size is not None else 'Unavailable'} {row['sample_unit']} | {row['task']} |")
    lines.extend(("", "The experimental comparison preserves each measurement's scope and source hash.", "",
                  "## CPU performance", "", performance["scope"] + ".", "",
                  "| Stage | Initial s | Measured median s |", "| --- | ---: | ---: |"))
    rollup = performance["rollup"]
    peak = rollup["max_peak_working_set_bytes"]
    peak_mib = _number(peak / 2**20 if peak is not None else None)
    for stage, timing in rollup["stage_runtime"].items():
        lines.append(f"| {stage} | {_number(timing['initial_seconds'])} | "
                     f"{_number(timing['measured_median_seconds'])} |")
    lines.extend(("", f"Initial end-to-end wall time was {_number(rollup['initial_seconds'])} s. "
                  f"Measured median wall time was {_number(rollup['measured_median_seconds'])} s "
                  f"across {rollup['measured_repetitions']} repetitions.", "",
                  f"Measured median throughput was "
                  f"{_number(rollup['measured_median_component_image_records_per_second'])} records/s. "
                  f"Largest subprocess peak was {peak_mib} MiB.",
                  "", performance["cache_conditions"], "", performance["per_case_timing_scope"], "",
                  "[Evaluation summary](evaluation_summary.json) · "
                  "[Localization](localization_comparison.json) · [Recognition](recognition_evaluation.json) · "
                  "[Experiments](experimental_comparison.json) · [Performance](performance_benchmark.json)", ""))
    if performance["skipped_repetitions"]:
        lines.extend((f"Skipped measured repetitions {performance['skipped_repetitions']}. "
                      f"{performance['skip_reason']}", ""))
    if case_medians := rollup["per_case_measured_median_seconds"]:
        lines.extend(("## Per-case measured medians", "",
                      "| Case | Global registration s | Classical preparation s | Visualization s |",
                      "| --- | ---: | ---: | ---: |"))
        for key, timing in case_medians.items():
            lines.append(f"| {key} | {_number(timing['global_registration_wall_seconds'])} | "
                         f"{_number(timing['classical_preparation_seconds'])} | "
                         f"{_number(timing['visualization_seconds'])} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/step10"))
    parser.add_argument("--repetitions", type=int, choices=range(4), default=3)
    parser.add_argument("--time-budget-seconds", type=float, default=900)
    parser.add_argument("--reuse-performance", action="store_true",
                        help="Rebuild evaluation and summary from an existing performance benchmark")
    args = parser.parse_args(argv)
    output = (ROOT / args.output_dir).resolve()
    try:
        summary, localization, recognition, experiments = evaluate(ROOT)
        performance = (read_json(output / "performance_benchmark.json") if args.reuse_performance
                       else benchmark(ROOT, output, repetitions=args.repetitions,
                                      time_budget_seconds=args.time_budget_seconds))
        performance["rollup"] = performance_rollup(performance)
        performance["sources"] = [source_reference(ROOT, path) for path in (
            "configs/dataset_manifest.json", "reports/dataset_inventory.json", PREDICTIONS,
        )]
        frozen = read_json(ROOT / PREDICTIONS)["records"]
        for run in performance["runs"]:
            relative = Path(run["run_directory"]) / PREDICTIONS
            inspection = source_reference(output, relative.as_posix())
            if inspection["available"]:
                if inspection["sha256"] != run["isolated_inspection_sha256"]:
                    raise ValueError(f"Isolated benchmark inspection hash mismatch for {relative}")
                run.update(compare_inspection_records(frozen, read_json(output / relative)["records"]))
        for name, document in (
            ("evaluation_summary", summary), ("localization_comparison", localization),
            ("recognition_evaluation", recognition), ("experimental_comparison", experiments),
            ("performance_benchmark", performance),
        ):
            write_artifact(output / f"{name}.json", document)
        (output / "benchmark_summary.md").write_text(
            render_summary(localization, recognition, experiments, performance), encoding="utf-8",
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Evaluation or benchmark failed: {error}\n")
    print(f"Evaluation and benchmark artifacts: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
