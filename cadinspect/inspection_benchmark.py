"""Run the existing CPU inspection commands in isolated workspaces."""

from collections import Counter
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

from .image_io import write_artifact


STAGES = (
    "dataset_validation", "cad_extraction", "registration_and_preparation",
    "corrected_hybrid", "visualization", "structured_reporting",
)
REUSED = (
    "outputs/step7c/annotation/review_index.json",
    "outputs/step7c/local_registration/automatic_predictions.json",
    "outputs/step7d/hardware_matching/reference_selection.json",
)
CHILD = """
import json, runpy, sys
from pathlib import Path
sys.argv = sys.argv[1:]
try:
    module = ".".join(Path(sys.argv[0]).with_suffix("").parts)
    runpy.run_module(module, run_name="__main__", alter_sys=True)
except SystemExit as exit:
    if exit.code not in (None, 0):
        raise
from scripts.visualize_inspection import peak_memory_bytes
print("BENCHMARK_PROCESS " + json.dumps({"peak_working_set_bytes": peak_memory_bytes()}))
"""


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _fingerprint(path):
    import hashlib

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _snapshot(root):
    return {path.relative_to(root).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns)
            for path in root.rglob("*") if path.is_file()}


def _hardware():
    cpu = platform.processor()
    memory = None
    if sys.platform == "win32":
        import ctypes
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        *[(name, ctypes.c_uint64) for name in (
                            "total", "available", "page_total", "page_available",
                            "virtual_total", "virtual_available", "extended_available",
                        )]]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            memory = status.total
    elif hasattr(os, "sysconf"):
        try:
            memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError):
            pass
    return {
        "cpu": cpu or platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "ram_bytes": memory,
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "dependency_versions": {name: version(name) for name in (
            "numpy", "Pillow", "opencv-python-headless",
        )},
        "acceleration": "CPU pipeline; no GPU inference run",
    }


def _seed(workspace, run):
    for directory in ("cadinspect", "scripts", "configs", "data/raw"):
        shutil.copytree(workspace / directory, run / directory,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    index = Path(REUSED[0])
    assets = sorted({str(index.parent / row["photo"]).replace("\\", "/")
                     for row in _read(workspace / index)["entries"]})
    reused = {}
    for name in (*REUSED, *assets):
        source, target = workspace / name, run / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        reused[name] = _fingerprint(source)
    return reused


def _commands(run):
    manifest = _read(run / "configs/dataset_manifest.json")
    registration = []
    for assembly in manifest["assemblies"]:
        key = assembly["id"]
        base = ["scripts/register_images.py", "--assembly", key, "--landmarks",
                f"configs/landmarks/{key}.json", "--write-masks"]
        registration.append((key, base))
        registration.extend((f"{key}__{variant['id']}", [*base, "--photo-variant", variant["id"]])
                            for variant in manifest["photo_variants"] if variant["assembly_id"] == key)
    return {
        "dataset_validation": [(None, ["scripts/validate_dataset.py", "--output",
                                       "outputs/benchmark_dataset_validation.json"])],
        "cad_extraction": [(None, ["scripts/extract_components.py"])],
        "registration_and_preparation": [
            *registration, (None, ["scripts/inspect_components.py", "--all", "--compare-variants"]),
            (None, ["scripts/investigate_stencil_centers.py", "predict"]),
        ],
        "corrected_hybrid": [(None, ["scripts/inspect_hybrid.py", "predict", "--reference"])],
        "visualization": [(None, ["scripts/visualize_inspection.py", "--all"])],
        "structured_reporting": [(None, ["scripts/generate_inspection_reports.py"])],
    }


def _execute(run, stage, commands, deadline):
    before = _snapshot(run / "outputs")
    started = perf_counter()
    jobs = []
    for index, (case, command) in enumerate(commands, 1):
        remaining = deadline - perf_counter()
        if remaining <= 0:
            raise TimeoutError(f"Benchmark budget exhausted before {stage}")
        begin = perf_counter()
        result = subprocess.run([sys.executable, "-c", CHILD, *command], cwd=run,
                                capture_output=True, text=True, errors="replace", timeout=remaining)
        elapsed = perf_counter() - begin
        log = run / "logs" / f"{stage}-{index:02d}.log"
        log.parent.mkdir(exist_ok=True)
        log.write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"{stage} failed with exit code {result.returncode}. See {log}")
        sample = [line.removeprefix("BENCHMARK_PROCESS ") for line in result.stdout.splitlines()
                  if line.startswith("BENCHMARK_PROCESS ")]
        if len(sample) != 1:
            raise RuntimeError(f"Missing process measurement for {stage}. See {log}")
        jobs.append({
            "command": command, "case_id": case, "runtime_seconds": elapsed,
            "log_path": log.relative_to(run).as_posix(), **json.loads(sample[0]),
        })
    runtime = perf_counter() - started
    after = _snapshot(run / "outputs")
    changed = [current[0] for path, current in after.items() if current != before.get(path)]
    return {
        "stage": stage, "runtime_seconds": runtime,
        "peak_working_set_bytes": _peak(jobs),
        "artifact_count": len(changed), "artifact_size_bytes": sum(changed), "commands": jobs,
    }


def _peak(rows):
    return max((row["peak_working_set_bytes"] for row in rows
                if row["peak_working_set_bytes"] is not None), default=None)


def compare_inspection_records(frozen, reproduced):
    """Compare benchmark results while excluding the two classical timer fields."""
    reference = {row["component_id"]: row for row in frozen}
    actual = {row["component_id"]: row for row in reproduced}
    if reference.keys() != actual.keys():
        raise ValueError("Isolated benchmark produced a different component inventory")

    def without_timers(row):
        provenance = row.get("evidence_provenance", {})
        match = provenance.get("classical_match")
        if match is None:
            return row
        return row | {"evidence_provenance": provenance | {"classical_match": {
            key: value for key, value in match.items() if key not in {"feature_seconds", "search_seconds"}
        }}}

    return {
        "status_differences_from_frozen": sum(
            reference[key]["final_status"] != actual[key]["final_status"] for key in reference
        ),
        "non_timing_record_differences_from_frozen": sum(
            without_timers(reference[key]) != without_timers(actual[key]) for key in reference
        ),
    }


def _cases(run, stages):
    registration = {job["case_id"]: job["runtime_seconds"] for job in stages[2]["commands"]
                    if job["case_id"] is not None}
    cases = _read(run / "outputs/step8/visualization_manifest.json")["cases"]
    results = []
    for case in cases:
        key = case["case_id"]
        classical = _read(run / f"outputs/inspection_cv/{key}/inspection.json")
        results.append({
            "case_id": key, "component_image_records": case["record_count"],
            "global_registration_wall_seconds": registration[key],
            "classical_preparation_seconds": classical["timings"]["total_seconds"],
            "visualization_seconds": case["runtime_seconds"],
        })
    return results


def validate_benchmark_run(run):
    """Check timing, inventory and throughput consistency for a completed run."""
    if [stage["stage"] for stage in run["stages"]] != list(STAGES):
        raise ValueError("Benchmark stages are missing or out of order")
    elapsed = run["end_to_end_seconds"]
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid end-to-end runtime")
    for stage in run["stages"]:
        duration = stage["runtime_seconds"]
        if (not math.isfinite(duration) or not 0 < duration <= elapsed
                or stage["artifact_count"] < 0 or stage["artifact_size_bytes"] < 0
                or stage["peak_working_set_bytes"] is not None and stage["peak_working_set_bytes"] <= 0):
            raise ValueError(f"Invalid measurement for {stage['stage']}")
    if sum(stage["runtime_seconds"] for stage in run["stages"]) > elapsed:
        raise ValueError("Stage timings exceed end-to-end runtime")
    count = run["component_image_records"]
    if count <= 0 or sum(case["component_image_records"] for case in run["cases"]) != count:
        raise ValueError("Benchmark case counts do not reconcile")
    if not math.isclose(run["component_image_records_per_second"], count / elapsed):
        raise ValueError("Benchmark throughput does not reconcile")
    if run["peak_working_set_bytes"] != _peak(run["stages"]):
        raise ValueError("Benchmark peak does not match its stages")
    for key in ("artifact_count", "artifact_size_bytes"):
        if run[key] != sum(stage[key] for stage in run["stages"]):
            raise ValueError(f"Benchmark {key} does not reconcile")


def benchmark(workspace, output, *, repetitions=3, time_budget_seconds=900):
    """Run one initial attempt and up to three serial measured repetitions."""
    if not 0 <= repetitions <= 3 or not math.isfinite(time_budget_seconds) or time_budget_seconds <= 0:
        raise ValueError("Use 0–3 repetitions and a positive finite time budget")
    copies = ("cadinspect", "scripts", "configs", "data/raw")
    if any(output.resolve().is_relative_to((workspace / name).resolve()) for name in copies):
        raise ValueError("Benchmark output must be outside the copied input trees")
    runs_dir = output / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    session = runs_dir / f"cpu-{uuid4().hex[:12]}"
    session.mkdir()
    baseline = _read(workspace / "outputs/step7d/hybrid_corrected/inspection.json")["records"]
    result = {
        "schema_version": 1, "hardware": _hardware(),
        "scope": "CPU workflow with regenerated preparation and explicitly reused upstream artifacts",
        "raw_only": False, "requested_measured_repetitions": repetitions,
        "time_budget_seconds": time_budget_seconds,
        "cache_conditions": "Fresh output workspace per run. OS file cache not flushed. Serial subprocesses.",
        "per_case_timing_scope": "Global registration, classical preparation, and visualization. "
                                 "Other stages run in batches and have no case timings.",
        "memory_definition": "Largest peak working set of a single stage subprocess. Stages run serially.",
        "artifact_accounting": "New or changed files under each run's outputs directory; copied inputs "
                               "and instrumentation logs are excluded.",
        "runs": [], "skipped_repetitions": [],
    }
    deadline = perf_counter() + time_budget_seconds
    for index in range(repetitions + 1):
        if index and deadline - perf_counter() < result["runs"][-1]["end_to_end_seconds"] * 1.2:
            result["skipped_repetitions"] = list(range(index, repetitions + 1))
            result["skip_reason"] = "Remaining budget below 1.2 times the preceding run wall time."
            break
        run = session / f"run-{index:02d}"
        run.mkdir()
        reused = _seed(workspace, run)
        print(f"Benchmark run {index}/{repetitions} | {run}", flush=True)
        started = perf_counter()
        stages = []
        try:
            for stage, commands in _commands(run).items():
                row = _execute(run, stage, commands, deadline)
                stages.append(row)
                print(f"  {stage}: {row['runtime_seconds']:.2f}s", flush=True)
        except (TimeoutError, subprocess.TimeoutExpired):
            if index == 0:
                raise
            result["skipped_repetitions"] = list(range(index, repetitions + 1))
            result["skip_reason"] = "The overall budget expired during a measured run."
            result["incomplete_run"] = {
                "run_directory": run.relative_to(output).as_posix(),
                "completed_stages": [row["stage"] for row in stages],
            }
            break
        elapsed = perf_counter() - started
        inspection = run / "outputs/step7d/hybrid_corrected/inspection.json"
        records = _read(inspection)["records"]
        run_result = {
            "run_index": index, "kind": "initial" if index == 0 else "measured",
            "run_directory": run.relative_to(output).as_posix(),
            "reused_inputs_sha256": reused,
            "end_to_end_seconds": elapsed, "stages": stages,
            "peak_working_set_bytes": _peak(stages),
            "artifact_count": sum(stage["artifact_count"] for stage in stages),
            "artifact_size_bytes": sum(stage["artifact_size_bytes"] for stage in stages),
            "component_image_records": len(records),
            "component_image_records_per_second": len(records) / elapsed,
            "status_counts": dict(Counter(row["final_status"] for row in records)),
            **compare_inspection_records(baseline, records),
            "isolated_inspection_sha256": _fingerprint(inspection),
            "cases": _cases(run, stages),
        }
        validate_benchmark_run(run_result)
        result["runs"].append(run_result)
        write_artifact(output / "performance_benchmark.json", result)
    result["completed_measured_repetitions"] = len(result["runs"]) - 1
    write_artifact(output / "performance_benchmark.json", result)
    return result
