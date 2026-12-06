"""Export Step 9 inspection reports from frozen Step 7D.3 and Step 8 artifacts."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

from PIL import Image

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.config import relative_path, resolve_input
from cadinspect.dataset import Dataset
from cadinspect.image_io import write_artifact
from cadinspect.inspection_reporting import (
    SCHEMA_VERSION, build_case_report, build_dataset_report, count_statuses, render_summary,
)
from scripts.visualize_inspection import (
    CASE_FILES, DATASET_MANIFEST, INSPECTION, ROOT, file_sha256, group_records, peak_memory_bytes,
    reference_path,
)


STEP8_MANIFEST = Path("outputs/step8/visualization_manifest.json")
REPORT_SCHEMA = Path("configs/inspection_report_schema.json")
OUTPUT = Path("outputs/step9")


def read_input(path, workspace):
    payload = path.read_bytes()
    return json.loads(payload), {"path": reference_path(path, workspace),
                                 "sha256": hashlib.sha256(payload).hexdigest()}


def validate_image_artifact(artifact, root, workspace, *, expected_path):
    relative = relative_path(artifact["path"], "visualization artifact path")
    if relative != expected_path:
        raise ValueError(f"Unexpected visualization artifact: {relative.as_posix()}")
    path = resolve_input(root, relative)
    if path.stat().st_size != artifact["size_bytes"] or file_sha256(path) != artifact["sha256"]:
        raise ValueError(f"Visualization artifact size or hash mismatch: {relative.as_posix()}")
    with Image.open(path) as image:
        if image.format != "PNG" or list(image.size) != artifact["dimensions_wh"]:
            raise ValueError(f"Visualization file format or dimensions mismatch: {relative.as_posix()}")
    return artifact | {"path": reference_path(path, workspace)}


def validate_visualization(document, groups, contract_hash, root, workspace):
    """Reconcile each Step 8 case and validate every linked visualization image."""
    if document["schema_version"] != 1 or document["selection"] != "all":
        raise ValueError("Expected the full Step 8 visualization manifest version 1")
    records = [row for group in groups.values() for row in group]
    counts = count_statuses(records)
    contract = document["inspection_contract"]
    for item in (document, contract):
        if item["record_count"] != len(records) or item["status_counts"] != counts:
            raise ValueError("Visualization manifest totals disagree with the frozen inspection")
    if contract["sha256"] != contract_hash:
        raise ValueError("Visualization input hash does not match the frozen inspection")
    cases = {case["case_id"]: case for case in document["cases"]}
    if len(cases) != len(document["cases"]) or cases.keys() != groups.keys():
        raise ValueError("Visualization cases do not match the inspection cases")
    contact = validate_image_artifact(document["contact_sheet"], root, workspace,
                                      expected_path=Path("contact_sheet.png"))
    if contact.get("reduced_resolution") is not True:
        raise ValueError("Visualization contact sheet must be identified as reduced resolution")
    for case_id, case in cases.items():
        rows = groups[case_id]
        if case["record_count"] != len(rows) or case["status_counts"] != count_statuses(rows):
            raise ValueError(f"{case_id}: visualization counts disagree with the frozen inspection")
        if set(case["artifacts"]) != set(CASE_FILES):
            raise ValueError(f"{case_id}: visualization must reference all four case artifacts")
        artifacts = {
            name: validate_image_artifact(case["artifacts"][name], root, workspace,
                                          expected_path=Path(case_id, name))
            for name in CASE_FILES
        }
        for role in ("cad", "photo"):
            if artifacts[f"annotated_{role}.png"]["dimensions_wh"] != case["sources"][role]["dimensions_wh"]:
                raise ValueError(f"{case_id}: annotated {role} is not native resolution")
        cases[case_id] = case | {"artifacts": artifacts}
    artifacts = [contact, *(item for case in cases.values() for item in case["artifacts"].values())]
    if (document["image_artifact_count"] != len(artifacts)
            or document["image_artifact_size_bytes"] != sum(item["size_bytes"] for item in artifacts)):
        raise ValueError("Visualization manifest artifact totals do not reconcile")
    return cases, contact


def case_sources(dataset, sample, photo_path, case, rows, workspace):
    sources = {}
    for role, asset in (("cad", sample.cad), ("photo", photo_path), ("stencil", sample.mask)):
        path = resolve_input(dataset.manifest.root, asset)
        with Image.open(path) as image:
            sources[role] = {"path": reference_path(path, workspace), "dimensions_wh": list(image.size)}
        if sources[role] != case["sources"][role]:
            raise ValueError(f"{case['case_id']}: {role} source differs from Step 8")
    if any(row["image_size_wh"] != sources["photo"]["dimensions_wh"] for row in rows):
        raise ValueError(f"{case['case_id']}: photo dimensions differ from the frozen inspection")
    mapping = resolve_input(dataset.manifest.root, sample.mapping)
    sources["component_mapping"] = {"path": reference_path(mapping, workspace)}
    return sources


def write_text(path, contents):
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        staged = Path(file.name)
    try:
        staged.write_text(contents, encoding="utf-8", newline="\n")
        staged.replace(path)
        return path.stat().st_size
    finally:
        staged.unlink(missing_ok=True)


def run(workspace, inspection, visualization, dataset_manifest, output):
    started = perf_counter()
    dataset = Dataset.from_manifest(dataset_manifest)
    contract, contract_source = read_input(inspection, workspace)
    visual, visual_source = read_input(visualization, workspace)
    expected, grouped = group_records(contract, dataset)
    visual_cases, contact = validate_visualization(
        visual, grouped, contract_source["sha256"], visualization.parent, workspace,
    )
    provenance = {
        "inspection_contract": contract_source,
        "visualization_manifest": visual_source,
        "dataset_manifest": {"path": reference_path(dataset_manifest, workspace),
                             "sha256": file_sha256(dataset_manifest)},
    }
    node_ids = {sample.id: {part.stencil_value: part.node_id for part in dataset.load_components(sample)}
                for sample in dataset.manifest.assemblies}
    cases = []
    for case_id in sorted(grouped):
        rows = grouped[case_id]
        sample, photo_path = expected[case_id]
        view = visual_cases[case_id]
        cases.append(build_case_report(
            case_id, rows, node_ids=node_ids[sample.id],
            sources=case_sources(dataset, sample, photo_path, view, rows, workspace),
            artifacts=view["artifacts"], provenance=provenance, warnings=view.get("warnings", ()),
        ))

    case_paths = {case_id: Path("cases", f"{case_id}.json") for case_id in grouped}
    aggregate = build_dataset_report(cases, case_paths, provenance)
    aggregate["contact_sheet"] = contact
    products = {case_paths[case["case_id"]]: case for case in cases}
    products[Path("dataset_report.json")] = aggregate
    products[Path("inspection_summary.md")] = render_summary(aggregate)
    manifest_path = Path("report_manifest.json")
    protected_roots = (dataset.manifest.root, visualization.parent, inspection.parent)
    for relative in (*products, manifest_path):
        target = (output / relative).resolve()
        if (not target.is_relative_to(output) or target == dataset_manifest
                or any(target.is_relative_to(root) for root in protected_roots)):
            raise ValueError(f"Report output would escape the output directory or overlap an input: {target}")

    entries = []
    for relative, content in products.items():
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        size = write_text(path, content) if isinstance(content, str) else write_artifact(path, content)
        entries.append({"path": relative.as_posix(), "size_bytes": size, "sha256": file_sha256(path)})
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "case_report_schema": {"path": reference_path(ROOT / REPORT_SCHEMA, workspace),
                               "sha256": file_sha256(ROOT / REPORT_SCHEMA)},
        "evidence_provenance": provenance,
        "case_count": aggregate["case_count"],
        "component_count": aggregate["component_count"],
        "status_counts": aggregate["status_counts"],
        "artifacts": entries,
    }
    manifest_size = write_artifact(output / manifest_path, manifest)
    total = manifest_size + sum(entry["size_bytes"] for entry in entries)
    elapsed = perf_counter() - started
    print(f"{aggregate['case_count']} cases, {aggregate['component_count']} component records, "
          f"{aggregate['overall_conclusion']}")
    print(f"{output}: {len(entries)+1} artifacts, {total} bytes, {elapsed:.3f}s, "
          f"peak {peak_memory_bytes()} bytes")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--inspection", type=Path, default=INSPECTION)
    parser.add_argument("--visualization-manifest", type=Path, default=STEP8_MANIFEST)
    parser.add_argument("--dataset-manifest", type=Path, default=DATASET_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    workspace = args.workspace.resolve()
    try:
        run(workspace, (workspace / args.inspection).resolve(),
            (workspace / args.visualization_manifest).resolve(),
            (workspace / args.dataset_manifest).resolve(), (workspace / args.output_dir).resolve())
    except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
        parser.exit(1, f"Report generation failed: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
