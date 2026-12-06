"""Execute the configured CPU inspection batch in a separate workspace."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
from jsonschema import Draft202012Validator

from .config import read_json, relative_path, resolve_input
from .dataset import Dataset, load_components
from .image_io import load_image, load_mask, write_artifact
from .inspection_benchmark import CHILD, REUSED, _commands, _fingerprint, compare_inspection_records
from .inspection_reporting import count_statuses, validate_case_report


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("outputs/runs")
MANIFEST = "run_manifest.json"
DATASET = Path("configs/dataset_manifest.json")
INSPECTION = Path("outputs/step7d/hybrid_corrected/inspection.json")
VISUAL = Path("outputs/step8/visualization_manifest.json")
REPORT = Path("outputs/step9/dataset_report.json")
REPORT_MANIFEST = REPORT.with_name("report_manifest.json")
SCHEMA = Path("configs/inspection_report_schema.json")
STAGES = ("dataset_validation", "cad_extraction", "registration_and_preparation",
          "guarded_preparation", "corrected_hybrid", "visualization", "structured_reporting")
CASE_IDS = {
    "AI_sample_CAD", "AI_sample_CAD__TestImage", "AI_sample_CAD__TestImage2",
    "AI_sample_CAD__TestImage3", "TestCase2",
}


class PipelineError(ValueError):
    """A required input, execution condition, or generated artifact is invalid."""


def inspect_inputs(root):
    """Resolve the dataset-specific input inventory before starting a subprocess."""
    dataset = Dataset.from_manifest(root / DATASET)
    config = dataset.manifest
    cases = {sample.id for sample in config.assemblies}
    cases.update(f"{v.assembly_id}__{v.id}" for v in config.variants)
    if cases != CASE_IDS or config.root != resolve_input(root, Path("data/raw")):
        raise PipelineError("The supported batch requires the original five-case dataset configuration.")
    raw = [getattr(sample, role) for sample in config.assemblies for role in ("cad", "real", "mask", "mapping")]
    raw.extend(v.photo for v in config.variants)
    inventory = read_json(root / "reports/dataset_inventory.json")["files"]
    if len(raw) != 11 or {p.as_posix() for p in raw} != set(inventory):
        raise PipelineError("The configured dataset paths disagree with the 11-file inventory.")
    reused = [Path(name) for name in REUSED]
    index = read_json(resolve_input(root, reused[0]))
    assets = {relative_path(row["photo"], "Review-index image") for row in index["entries"]}
    if len(assets) != len(CASE_IDS) or any(path.parent != Path("assets") or path.suffix.lower() != ".png"
                                           for path in assets):
        raise PipelineError("The saved review index must reference five PNG assets.")
    reused.extend(reused[0].parent / path for path in sorted(assets))
    configs = [DATASET, SCHEMA, *(Path("configs") / name for name in (
        "inspection_cv.json", "local_registration.json", "structural_inspection.json",
    )), *(Path("configs/landmarks") / f"{sample.id}.json" for sample in config.assemblies)]
    raw_paths = [Path("data/raw") / name for name in raw]
    fingerprints = {}
    for name in (*raw_paths, *configs, *reused):
        source = resolve_input(root, name)
        if not source.is_file():
            raise PipelineError(f"Required input is unavailable: {name.as_posix()}")
        fingerprints[name.as_posix()] = _fingerprint(source)
    for name in raw:
        if fingerprints[(Path("data/raw") / name).as_posix()] != inventory[name.as_posix()]["sha256"]:
            raise PipelineError(f"Dataset fingerprint mismatch: {name.as_posix()}")
    return {
        "case_ids": sorted(cases), "dataset_manifest": DATASET.as_posix(),
        "input_fingerprints": fingerprints,
        "reused_preparation": {name.as_posix(): fingerprints[name.as_posix()] for name in reused},
    }


def _stage_commands(workspace):
    commands = _commands(workspace)
    jobs = commands["registration_and_preparation"]
    commands["registration_and_preparation"], commands["guarded_preparation"] = jobs[:-1], jobs[-1:]
    commands["dataset_validation"] = [(None, ["scripts/validate_dataset.py", "--output",
                                             "outputs/dataset_validation.json"])]
    return commands


def _seed(root, workspace, inputs):
    for name in ("cadinspect", "scripts"):
        shutil.copytree(resolve_input(root, Path(name)), workspace / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name, digest in inputs["input_fingerprints"].items():
        path = relative_path(name, "Execution input")
        target = workspace / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resolve_input(root, path), target)
        if _fingerprint(target) != digest:
            raise PipelineError(f"Input changed while preparing the workspace: {name}")


def _execute(workspace, args, log, timeout):
    with log.open("wb") as stream:
        process = subprocess.run([sys.executable, "-c", CHILD, *args], cwd=workspace, shell=False,
                                 stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
    if process.returncode:
        raise PipelineError(f"Command returned exit code {process.returncode}. See {log.name}.")
    for line in reversed(log.read_text(encoding="utf-8", errors="replace").splitlines()):
        if line.startswith("BENCHMARK_PROCESS "):
            return json.loads(line.removeprefix("BENCHMARK_PROCESS "))["peak_working_set_bytes"]
    return None


def validate_outputs(workspace, expected_cases):
    """Reconcile newly generated reports, prediction statuses, images and hashes."""
    from scripts.generate_inspection_reports import validate_visualization
    from scripts.visualize_inspection import group_records

    inspection = read_json(workspace / INSPECTION)
    dataset = Dataset.from_manifest(workspace / DATASET)
    _, groups = group_records(inspection, dataset)
    if set(groups) != set(expected_cases):
        raise PipelineError("The generated inspection has an incomplete case inventory.")
    digest = _fingerprint(workspace / INSPECTION)
    visual, _ = validate_visualization(read_json(workspace / VISUAL), groups, digest,
                                       workspace / VISUAL.parent, workspace)
    aggregate = read_json(workspace / REPORT)
    report_manifest = read_json(workspace / REPORT_MANIFEST)
    counts = count_statuses(inspection["records"])
    for document in (aggregate, report_manifest):
        if (document["schema_version"] != 1 or document["status_counts"] != counts
                or document["component_count"] != len(inspection["records"])
                or document["case_count"] != len(groups)
                or document["evidence_provenance"]["inspection_contract"]["sha256"] != digest
                or document["evidence_provenance"]["visualization_manifest"]["sha256"]
                != _fingerprint(workspace / VISUAL)):
            raise PipelineError("Generated report totals or provenance disagree with the generated inspection.")
    entries = aggregate["cases"]
    if len(entries) != len(groups) or {entry["case_id"] for entry in entries} != set(groups):
        raise PipelineError("Generated dataset report has an incomplete case list.")
    expected = {"dataset_report.json", "inspection_summary.md"}
    validator = Draft202012Validator(read_json(workspace / SCHEMA))
    for entry in entries:
        case = entry["case_id"]
        path = relative_path(entry["report_path"], "Case report")
        if path != Path("cases") / f"{case}.json":
            raise PipelineError(f"Unexpected generated case report path for {case}.")
        report = read_json(resolve_input(workspace / REPORT.parent, path))
        error = next(validator.iter_errors(report), None)
        if error:
            raise PipelineError(f"Invalid generated report schema for {case}: {error.message}")
        validate_case_report(report)
        expected_predictions = {row["component_id"]: row["final_status"] for row in groups[case]}
        if (report["case_id"] != case or report["visualization_artifacts"] != visual[case]["artifacts"]
                or any(report[key] != entry[key] for key in ("status_counts", "component_count", "overall_conclusion"))
                or {row["component_id"]: row["final_status"] for row in report["component_results"]}
                != expected_predictions):
            raise PipelineError(f"Generated report or image references disagree with the inspection for {case}.")
        expected.add(path.as_posix())
    artifacts = report_manifest["artifacts"]
    if len(artifacts) != len(expected) or {item["path"] for item in artifacts} != expected:
        raise PipelineError("The generated report manifest does not list all expected reports.")
    for item in artifacts:
        path = resolve_input(workspace / REPORT.parent, relative_path(item["path"], "Report artifact"))
        if path.stat().st_size != item["size_bytes"] or _fingerprint(path) != item["sha256"]:
            raise PipelineError(f"Generated report failed its integrity check: {path.name}")
    return inspection


def run_inspection(root=ROOT, *, stage_timeout=300, on_update=None):
    """Run once with exclusive execution and atomically publish progress and outcome."""
    if not math.isfinite(stage_timeout) or stage_timeout <= 0:
        raise PipelineError("The stage timeout must be positive.")
    root = Path(root).resolve()
    runs = resolve_input(root, RUNS)
    runs.mkdir(parents=True, exist_ok=True)
    lock = runs / ".active"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise PipelineError("An inspection is already running. Check its run manifest before starting another.") from error
    started = perf_counter()
    run_id = uuid4().hex
    workspace = runs / run_id
    manifest = {
        "schema_version": 1, "run_id": run_id, "execution_mode": "supported_dataset_batch",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running", "error": None, "output_paths": {},
        "stages": [{"name": name, "status": "pending", "runtime_seconds": None, "logs": []}
                   for name in STAGES],
    }

    def publish():
        manifest["runtime_seconds"] = perf_counter() - started
        write_artifact(workspace / MANIFEST, manifest)
        if on_update:
            on_update(manifest)

    active = None
    try:
        workspace.mkdir()
        (workspace / "logs").mkdir()
        publish()
        inputs = inspect_inputs(root)
        manifest["inputs"] = inputs
        _seed(root, workspace, inputs)
        commands = _stage_commands(workspace)
        for stage in manifest["stages"]:
            active = stage
            stage["status"] = "running"
            begin = perf_counter()
            publish()
            peaks = []
            for index, (_, args) in enumerate(commands[stage["name"]], 1):
                log = Path("logs") / f"{stage['name']}-{index:02}.log"
                stage["logs"].append(log.as_posix())
                remaining = stage_timeout - (perf_counter() - begin)
                if remaining <= 0:
                    raise TimeoutError
                peak = _execute(workspace, args, workspace / log, remaining)
                if peak is not None:
                    peaks.append(peak)
                publish()
            if stage["name"] == "structured_reporting":
                generated = validate_outputs(workspace, inputs["case_ids"])
            stage.update(status="succeeded", runtime_seconds=perf_counter() - begin,
                         peak_working_set_bytes=max(peaks, default=None))
            active = None
            publish()
        if (root / INSPECTION).is_file():
            manifest["frozen_comparison"] = compare_inspection_records(
                read_json(root / INSPECTION)["records"], generated["records"])
        manifest["artifact_counts"] = {
            "generated_output_files": sum(
                path.relative_to(workspace).as_posix() not in inputs["reused_preparation"]
                for path in (workspace / "outputs").rglob("*") if path.is_file()
            ),
            "visualization_files": 1 + read_json(workspace / VISUAL)["image_artifact_count"],
            "report_files": 1 + len(read_json(workspace / REPORT_MANIFEST)["artifacts"]),
            "component_records": len(generated["records"]),
        }
        manifest["output_paths"] = {
            "inspection": INSPECTION.as_posix(), "visualization_manifest": VISUAL.as_posix(),
            "dataset_report": REPORT.as_posix(), "report_manifest": REPORT_MANIFEST.as_posix(),
        }
        manifest["status"] = "succeeded"
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        if active is not None:
            active.update(status="failed", runtime_seconds=perf_counter() - begin)
        message = "Stage timed out. Check the saved command log." if isinstance(
            error, (TimeoutError, subprocess.TimeoutExpired)) else str(error)
        manifest.update(status="failed", error={"stage": active["name"] if active else None, "message": message})
    finally:
        try:
            if workspace.is_dir():
                publish()
        finally:
            lock.rmdir()
    return manifest


def validate_custom_inputs(files):
    """Validate uploads in a temporary directory. Results are never classified."""
    if set(files) != {"cad", "photo", "stencil", "mapping"}:
        raise PipelineError("Supply a CAD image, photograph, stencil, and component mapping.")
    with TemporaryDirectory(prefix="cadinspect-custom-") as folder:
        paths = {}
        for role, (name, data) in files.items():
            path = PureWindowsPath(name)
            allowed = {"mapping": {".json"}, "stencil": {".bmp", ".png"}}
            if path.drive or name != path.name or path.suffix.lower() not in allowed.get(role, {".png", ".bmp"}):
                raise PipelineError(f"Invalid filename or extension for {role}.")
            target = Path(folder) / role / name
            target.parent.mkdir()
            target.write_bytes(data)
            paths[role] = target
        cad, _ = load_image(paths["cad"])
        photo, _ = load_image(paths["photo"])
        stencil, _ = load_mask(paths["stencil"])
        if cad.shape[:2] != stencil.shape[:2]:
            raise PipelineError("The stencil dimensions must match the CAD image.")
        parts = load_components(paths["mapping"], paths["stencil"].name)
        actual = set(map(int, np.unique(stencil[..., 0]))) - {0}
        defined = {part.stencil_value for part in parts}
        if actual - defined:
            raise PipelineError(f"Stencil IDs have no component definitions: {sorted(actual - defined)}.")
        return {"cad_dimensions_wh": list(cad.shape[1::-1]), "photo_dimensions_wh": list(photo.shape[1::-1]),
                "component_count": len(parts), "zero_area_stencils": sorted(defined - actual)}


def discover_runs(root):
    """Return valid run manifests, including failed and in-progress history."""
    directory = resolve_input(root, RUNS)
    results = {}
    for path in sorted(directory.glob(f"*/{MANIFEST}")):
        identifier = path.parent.name
        if len(identifier) != 32 or set(identifier) - set("0123456789abcdef"):
            continue
        try:
            document = read_json(resolve_input(directory, Path(identifier) / MANIFEST))
        except ValueError:
            continue
        if (isinstance(document, dict) and document.get("run_id") == identifier
                and document.get("schema_version") == 1
                and document.get("status") in {"running", "succeeded", "failed"}
                and isinstance(document.get("started_at_utc"), str)):
            results[identifier] = document
    return dict(sorted(results.items(), key=lambda item: item[1]["started_at_utc"], reverse=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-timeout", type=float, default=300)
    args = parser.parse_args()
    printed = set()

    def progress(manifest):
        if not printed:
            print(f"Run {manifest['run_id']}", flush=True)
            printed.add("start")
        for stage in manifest["stages"]:
            key = (stage["name"], stage["status"])
            if stage["status"] != "pending" and key not in printed:
                print(*key, flush=True)
                printed.add(key)
    result = run_inspection(stage_timeout=args.stage_timeout, on_update=progress)
    print(result["status"], result["runtime_seconds"], result["error"], flush=True)
    return int(result["status"] != "succeeded")


if __name__ == "__main__":
    sys.exit(main())
