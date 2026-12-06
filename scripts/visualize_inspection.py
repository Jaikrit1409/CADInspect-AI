"""Render the saved Step 7D.3 inspection without running detection."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.config import relative_path, resolve_input
from cadinspect.dataset import Dataset
from cadinspect.image_io import load_image, write_artifact
from cadinspect.inspection_visualization import (
    InspectionOverlay, OverlayOptions, render_cad_overlay, render_photo_overlay,
)
from cadinspect.schemas import InspectionStatus
from cadinspect.visualization import BACKGROUND, cad_preview


ROOT = Path(__file__).resolve().parents[1]
INSPECTION = Path("outputs/step7d/hybrid_corrected/inspection.json")
DATASET_MANIFEST = Path("configs/dataset_manifest.json")
OUTPUT = Path("outputs/step8")
CASE_FILES = ("annotated_cad.png", "annotated_photo.png", "cad_legend.png", "photo_legend.png")
CONTACT = "contact_sheet.png"
MANIFEST = "visualization_manifest.json"


def status_counts(records):
    counts = Counter(row["final_status"] for row in records)
    if counts.keys() - set(InspectionStatus):
        raise ValueError("Inspection contains an unknown final_status")
    return {status.value: counts[status] for status in InspectionStatus}


def group_records(document, dataset):
    if (not isinstance(document, dict) or type(document.get("schema_version")) is not int
            or document["schema_version"] != 1):
        raise ValueError("Expected Step 7D.3 inspection schema version 1")
    samples = {sample.id: sample for sample in dataset.manifest.assemblies}
    expected = {key: (sample, sample.real) for key, sample in samples.items()}
    for variant in dataset.manifest.variants:
        if variant.assembly_id is not None:
            photo_id = f"{variant.assembly_id}__{variant.id}"
            if photo_id in expected:
                raise ValueError(f"Duplicate configured photo ID {photo_id}")
            expected[photo_id] = samples[variant.assembly_id], variant.photo
    for photo_id in expected:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", photo_id):
            raise ValueError(f"Invalid case directory identifier {photo_id!r}")

    rows = document.get("records")
    if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Inspection records must be a nonempty array of objects")
    grouped = {photo_id: [] for photo_id in expected}
    identifiers = set()
    for row in rows:
        photo_id = row["photo_id"]
        if photo_id not in expected:
            raise ValueError(f"Unknown inspection case {photo_id!r}")
        sample, photo_path = expected[photo_id]
        stencil = row["stencil_value"]
        identifier = row["component_id"]
        if (type(stencil) is not int or not 1 <= stencil <= 255
                or identifier != f"{photo_id}--{stencil:03d}" or identifier in identifiers):
            raise ValueError(f"Invalid or duplicate component ID {identifier!r}")
        if (row["assembly_id"] != sample.id or row["photo_path"] != photo_path.as_posix()
                or row["cad_geometry"]["mask_path"] != sample.mask.as_posix()):
            raise ValueError(f"{identifier} disagrees with its configured assembly inputs")
        area = row["cad_geometry"]["area_px"]
        if type(area) is not int or area < 0 or (area == 0 and row["final_status"] != "NOT_ASSESSABLE"):
            raise ValueError(f"{identifier} has invalid CAD area or zero-area status")
        grouped[photo_id].append(row)
        identifiers.add(identifier)

    stencil_ids = {key: {part.stencil_value for part in dataset.load_components(sample)}
                   for key, sample in samples.items()}
    for photo_id, records in grouped.items():
        if {row["stencil_value"] for row in records} != stencil_ids[expected[photo_id][0].id]:
            raise ValueError(f"{photo_id} records do not cover the configured stencil inventory")
    counts = status_counts(rows)
    declared = document["status_counts"]
    if (not isinstance(declared, dict) or declared.keys() - counts.keys()
            or any(type(value) is not int or value < 0 for value in declared.values())
            or any(declared.get(status, 0) != count for status, count in counts.items())):
        raise ValueError("Inspection status_counts do not match its records")
    return expected, grouped


def projection_inputs(workspace, records):
    paths = set()
    for row in records:
        projected = row["projected_geometry"]
        if projected is None or projected["mask_path"] is None:
            continue
        source = relative_path(row["evidence_provenance"]["projection"], "projection provenance")
        mask = relative_path(projected["mask_path"], "projected mask path")
        paths.add(resolve_input(workspace, source))
        paths.add(resolve_input(workspace, source.parent / mask))
    return paths


def describe_overlay(overlay: InspectionOverlay):
    counts = Counter()
    missing = []
    for entry in overlay.components:
        if entry.geometry in (("zero CAD area",), ("no drawable geometry",)):
            missing.append({"component_id": entry.component_id, "status": entry.status,
                            "reason": entry.geometry[0]})
        else:
            counts.update(entry.geometry)
    return {
        "records_with_geometry": len(overlay.components) - len(missing),
        "records_by_geometry_type": dict(sorted(counts.items())),
        "records_without_renderable_geometry": missing,
    }


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_image(output, relative, image):
    path = output / relative
    size_bytes = write_artifact(path, image)
    return {"path": relative.as_posix(), "dimensions_wh": list(image.size),
            "sha256": file_sha256(path), "size_bytes": size_bytes}


def reference_path(path, workspace):
    return (path.relative_to(workspace) if path.is_relative_to(workspace) else path).as_posix()


def render_case(photo_id, sample, photo_path, records, dataset, workspace, output, options):
    started = perf_counter()
    paths = {
        "cad": resolve_input(dataset.manifest.root, sample.cad),
        "stencil": resolve_input(dataset.manifest.root, sample.mask),
        "photo": resolve_input(dataset.manifest.root, photo_path),
    }
    cad, _ = dataset.load_sample_image(sample, "cad")
    stencil, _ = dataset.load_sample_image(sample, "mask")
    area = np.bincount(stencil[..., 0].ravel(), minlength=256)
    if any(int(area[row["stencil_value"]]) != row["cad_geometry"]["area_px"] for row in records):
        raise ValueError(f"{photo_id}: saved CAD areas disagree with the original stencil")
    cad_overlay = render_cad_overlay(cad, stencil, records, options=options)
    cad_source_size, stencil_size = cad.shape[1::-1], stencil.shape[1::-1]
    del cad, stencil
    photo, _ = load_image(paths["photo"])
    photo_overlay = render_photo_overlay(photo, records, workspace=workspace, options=options)
    del photo

    folder = output / photo_id
    folder.mkdir(parents=True, exist_ok=True)
    images = (cad_overlay.image, photo_overlay.image, cad_overlay.legend(f"{photo_id} | CAD"),
              photo_overlay.legend(f"{photo_id} | Photograph"))
    artifacts = {name: write_image(output, Path(photo_id, name), image)
                 for name, image in zip(CASE_FILES, images, strict=True)}
    sources = {
        role: {"path": reference_path(paths[role], workspace), "dimensions_wh": list(size)}
        for role, size in (("cad", cad_source_size), ("stencil", stencil_size),
                           ("photo", photo_overlay.image.size))
    }
    geometry = {"cad": describe_overlay(cad_overlay), "photo": describe_overlay(photo_overlay)}
    warnings = []
    for view, details in geometry.items():
        if missing := details["records_without_renderable_geometry"]:
            warnings.append(f"{view}: {len(missing)} records have no renderable geometry. "
                            "Each record remains in the legend and manifest.")
    if geometry["photo"]["records_by_geometry_type"].get("expected projection bounds"):
        warnings.append("Some expected projections use saved bounds because no raster mask was recorded.")
    if any((row["validity"] or {}).get("projected_invalid_alpha_px", 0) for row in records):
        warnings.append("Some expected projection pixels overlap invalid photograph alpha.")
    preview = tuple(cad_preview(np.asarray(image), 520) for image in images[:2])
    return {
        "case_id": photo_id,
        "assembly_id": sample.id,
        "record_count": len(records),
        "status_counts": status_counts(records),
        "sources": sources,
        "artifacts": artifacts,
        "rendered_geometry": geometry,
        "warnings": warnings,
        "runtime_seconds": perf_counter() - started,
    }, preview


def contact_sheet(previews):
    """Place resized CAD/photo pairs in rows and mark the preview scale explicitly."""
    width, gap, header = 520, 20, 64
    height = header + sum(max(cad.height, photo.height) + 48 for _, (cad, photo) in previews)
    sheet = Image.new("RGB", (2*width + 3*gap, height), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    title_font = ImageFont.load_default(size=23)
    font = ImageFont.load_default(size=16)
    draw.text((gap, 13), "Reduced-resolution contact sheet", fill="white", font=title_font)
    draw.text((gap, 43), "CAD overlay", fill="white", font=font)
    draw.text((width + 2*gap, 43), "Photograph overlay", fill="white", font=font)
    y = header
    for case_id, images in previews:
        draw.text((gap, y + 7), case_id, fill="white", font=font)
        for column, image in enumerate(images):
            x = gap + column * (width + gap) + (width - image.width)//2
            sheet.paste(image, (x, y + 32))
        y += max(image.height for image in images) + 48
    return sheet


def peak_memory_bytes():
    if sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024

    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
            *[(key, ctypes.c_size_t) for key in (
                "peak", "working", "quota_peak_paged", "quota_paged",
                "quota_peak_nonpaged", "quota_nonpaged", "pagefile", "peak_pagefile",
            )],
        ]

    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = wintypes.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    query.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    return counters.peak if query(current(), ctypes.byref(counters), counters.cb) else None


def run(workspace, inspection, dataset_manifest, output, case, options):
    started = perf_counter()
    dataset = Dataset.from_manifest(dataset_manifest)
    payload = inspection.read_bytes()
    expected, grouped = group_records(json.loads(payload), dataset)
    if case is not None and case not in grouped:
        raise ValueError(f"Unknown case {case!r}. Available cases: {', '.join(sorted(grouped))}")
    selected = [case] if case else sorted(grouped)
    all_rows = [row for rows in grouped.values() for row in rows]
    protected = projection_inputs(workspace, all_rows) | {inspection, dataset_manifest}
    targets = [output / name for name in (CONTACT, MANIFEST)]
    targets.extend(output / key / name for key in selected for name in CASE_FILES)
    for target in targets:
        resolved = target.resolve()
        if (not resolved.is_relative_to(output) or resolved.is_relative_to(dataset.manifest.root)
                or resolved in protected):
            raise ValueError(f"Output would escape the output directory or overlap an input: {target}")

    cases, previews = [], []
    for photo_id in selected:
        sample, photo_path = expected[photo_id]
        result, preview = render_case(photo_id, sample, photo_path, grouped[photo_id],
                                      dataset, workspace, output, options)
        cases.append(result)
        previews.append((photo_id, preview))
        print(f"{photo_id}: {result['record_count']} records in {result['runtime_seconds']:.2f}s",
              flush=True)
    sheet = write_image(output, Path(CONTACT), contact_sheet(previews))
    artifacts = [sheet, *(item for result in cases for item in result["artifacts"].values())]
    manifest = {
        "schema_version": 1,
        "inspection_contract": {
            "path": reference_path(inspection, workspace),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "record_count": len(all_rows),
            "status_counts": status_counts(all_rows),
        },
        "selection": case or "all",
        "record_count": sum(result["record_count"] for result in cases),
        "status_counts": status_counts(row for key in selected for row in grouped[key]),
        "rendering_configuration": asdict(options),
        "cases": cases,
        "contact_sheet": sheet | {"reduced_resolution": True, "thumbnail_max_side_px": 520},
        "runtime_seconds": perf_counter() - started,
        "peak_working_set_bytes": peak_memory_bytes(),
        "image_artifact_count": len(artifacts),
        "image_artifact_size_bytes": sum(item["size_bytes"] for item in artifacts),
    }
    manifest_size = write_artifact(output / MANIFEST, manifest)
    total_size = manifest["image_artifact_size_bytes"] + manifest_size
    print(f"{output}: {len(artifacts)+1} artifacts, {total_size} bytes, "
          f"{manifest['runtime_seconds']:.2f}s, peak {manifest['peak_working_set_bytes']} bytes")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true", help="Render all cases (default)")
    selection.add_argument("--case", help="Render one case by its inspection photo_id")
    parser.add_argument("--opacity", type=float, default=OverlayOptions.opacity)
    parser.add_argument("--contour-thickness", type=int, default=OverlayOptions.contour_thickness)
    parser.add_argument("--labels", action=argparse.BooleanOptionalAction, default=OverlayOptions.labels)
    parser.add_argument("--workspace", type=Path, default=ROOT,
                        help="Root for relative paths and saved projection provenance")
    parser.add_argument("--inspection", type=Path, default=INSPECTION)
    parser.add_argument("--dataset-manifest", type=Path, default=DATASET_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    workspace = args.workspace.resolve()
    try:
        options = OverlayOptions(args.opacity, args.contour_thickness, args.labels)
        run(workspace, (workspace / args.inspection).resolve(),
            (workspace / args.dataset_manifest).resolve(), (workspace / args.output_dir).resolve(),
            args.case, options)
    except (KeyError, OSError, TypeError, ValueError, IndexError, OverflowError) as error:
        parser.exit(1, f"Visualization failed: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
