"""Compare CAD-to-photo registration models and export guarded projections."""

import argparse
from collections import Counter
from dataclasses import asdict, fields, replace
import math
from pathlib import Path
import re
import sys
from time import perf_counter

import cv2
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.components import CropPadding, extract_components
from cadinspect.dataset import Dataset
from cadinspect.image_io import write_artifact
from cadinspect.projection import project_component
from cadinspect.registration import (
    MODEL_ORDER, MatchData, Model, QualityGates, RegistrationConfig, RegistrationState,
    alpha_valid, estimate_registration, feature_matches, load_landmarks, select_registration,
)
from cadinspect.visualization import (
    cad_preview, correspondence_preview, draw_projected, quality_panel,
    registered_previews, registration_comparison, title_panel,
)


def _serial_result(result):
    row = asdict(result)
    if result.matrix is not None:
        row["matrix"] = result.matrix.tolist()
    return row


def _destination(args, dataset, sample, variant):
    ids = [sample.id] if variant is None else [sample.id, variant.id]
    for identifier in ids:
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", identifier)
                or re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[0-9]", identifier, re.IGNORECASE)):
            raise ValueError(f"Unsafe output identifier: {identifier!r}")
    name = "__".join(ids)
    output = args.output_dir.resolve()
    folder = (output / name).resolve()
    protected = dataset.manifest.root, Path("data/raw").resolve()
    if folder.parent != output or any(folder.is_relative_to(root) for root in protected):
        raise ValueError("Output must be within the requested directory and outside raw data")
    return folder


def _matching_views(folder, cad, real, results, size):
    automatic = []
    for method in ("manual", "sift", "orb"):
        group = [item for item in results if item.method == method]
        if not group:
            continue
        best = select_registration(group) or max(group, key=lambda item: item.metrics.inliers)
        name = "landmark_matches.png" if method == "manual" else f"feature_matches_{method}.png"
        summary = f"{method.upper()}: {len(best.matches)} pairs | {best.metrics.inliers} inliers"
        write_artifact(folder / name, correspondence_preview(
            cad, real, size, best.matches, best.inlier_indices, title=summary, held_out=best.held_out))
        if method != "manual":
            automatic.append(best)
            write_artifact(folder / f"ransac_inliers_{method}.png", correspondence_preview(
                cad, real, size, best.matches, best.inlier_indices,
                title=f"{summary} | {best.model.value}", inliers_only=True))
    if automatic:
        representative = select_registration(automatic) or max(
            automatic, key=lambda item: (item.metrics.inliers, item.metrics.accepted_matches))
        label = f"{representative.method.upper()} | {representative.model.value}"
        for filename, inliers_only in (("feature_matches.png", False), ("ransac_inliers.png", True)):
            write_artifact(folder / filename, correspondence_preview(
                cad, real, size, representative.matches, representative.inlier_indices,
                title=label, inliers_only=inliers_only))


def _export_projections(folder, dataset, sample, cad, real, stencil, valid, selected, args):
    contours = cad_preview(real, args.preview_max_side)
    boxes = contours.copy()
    rows = []
    projection_seconds = 0.0
    reference_seconds = 0.0
    artifacts = set()
    if selected is not None:
        references = iter(extract_components(sample.id, cad, stencil, dataset.load_components(sample),
                                             CropPadding(pixels=0)))
        while True:
            started = perf_counter()
            reference = next(references, None)
            reference_seconds += perf_counter() - started
            if reference is None:
                break
            started = perf_counter()
            projection = project_component(reference, selected, valid)
            projection_seconds += perf_counter() - started
            row = {item.name: getattr(projection, item.name) for item in fields(projection)
                   if item.name != "mask_crop"}
            row["valid_area_px"] = projection.valid_area_px
            row["cad_area_px"] = reference.area_px
            row["mask_path"] = None
            if args.write_masks and projection.mask_crop is not None:
                name = f"stencil_{projection.reference_stencil:03d}_projected.png"
                row["mask_path"] = name
                artifacts.add(name)
                write_artifact(folder / name, Image.fromarray(projection.mask_crop))
            draw_projected(contours, boxes, projection)
            rows.append(row)
            del reference, projection
    for path in folder.glob("stencil_*_projected.png"):
        if path.name not in artifacts and re.fullmatch(r"stencil_[0-9]{3}_projected\.png", path.name):
            path.unlink()

    label = ("Expected CAD regions | accepted global fit" if selected is not None
             else "Projection withheld | no registration passed quality gates")
    write_artifact(folder / "projected_component_contours.png", title_panel(contours, label))
    write_artifact(folder / "projected_component_boxes.png", title_panel(boxes, label))
    write_artifact(folder / "projected_components.json", {
        "registration_accepted": selected is not None,
        "coordinate_system": "native real image, xyxy bounds with exclusive maxima",
        "components": rows,
    })
    return rows, reference_seconds, projection_seconds


def run(args, dataset, sample, variant, folder, config) -> bool:
    started = perf_counter()
    cad, cad_meta = dataset.load_sample_image(sample, "cad")
    real, real_meta = (dataset.load_variant_image(variant) if variant is not None
                       else dataset.load_sample_image(sample, "real"))
    stencil, stencil_meta = dataset.load_sample_image(sample, "mask")
    if stencil_meta.size != cad_meta.size:
        raise ValueError("CAD/mask dimension mismatch")
    foreground = stencil[:, :, 0] != 0
    valid = alpha_valid(real, config.min_alpha)
    if valid is not None and valid.all():
        valid = None
    models = MODEL_ORDER if args.model == "auto" else (Model(args.model),)
    methods = ("sift", "orb") if args.method == "compare" else (args.method,)
    landmarks = load_landmarks(args.landmarks) if args.landmarks is not None else None
    if args.method == "manual" and landmarks is None:
        raise ValueError("--method manual requires --landmarks")
    if args.method == "compare" and landmarks is not None:
        methods = ("manual", *methods)
    held_out = landmarks.held_out if landmarks else ()
    results = []
    timings = {}
    common = {"held_out": held_out, "foreground": foreground, "valid_real": valid}
    results.append(estimate_registration(MatchData(), cad_meta.size, real_meta.size,
                                         Model.IDENTITY, config, method="identity", **common))
    fitting_models = tuple(model for model in models if model is not Model.IDENTITY)
    manual_config = replace(config, gates=replace(config.gates, min_inliers=args.manual_min_inliers))
    for method in methods if fitting_models else ():
        if method == "identity":
            continue
        matches = (MatchData(landmarks.fit) if method == "manual" else feature_matches(
            cad, real, method, config, foreground=foreground, real_roi=args.real_roi))
        if method != "manual" and held_out:
            filtered = tuple(pair for pair in matches.points if all(
                math.dist(pair.cad, point.cad) > 16 and math.dist(pair.real, point.real) > 16
                for point in held_out
            ))
            matches = replace(matches, points=filtered)
        timings[method] = {"feature_seconds": matches.feature_seconds,
                           "matching_seconds": matches.matching_seconds}
        for model in fitting_models:
            method_config = manual_config if method == "manual" else config
            results.append(estimate_registration(matches, cad_meta.size, real_meta.size, model,
                                                 method_config, method=method, **common))
    selected = select_registration(results)
    state = (RegistrationState.ACCEPTED if selected else RegistrationState.LOW_CONFIDENCE
             if (len(results) == 1 or any(item.state is RegistrationState.LOW_CONFIDENCE
                                          for item in results[1:])) else RegistrationState.FAILED)
    folder.mkdir(parents=True, exist_ok=True)
    write_artifact(folder / "registration_comparison.png",
                   registration_comparison(cad, real, args.preview_max_side))
    _matching_views(folder, cad, real, results, args.preview_max_side)
    diagnostic = selected or results[0]
    if diagnostic.matrix is not None:
        title = f"{diagnostic.method.upper()} {diagnostic.model.value} | {diagnostic.state.value}"
        overlay, edges = registered_previews(cad, real, foreground, diagnostic.matrix,
                                             args.preview_max_side, title)
        write_artifact(folder / "registered_overlay.png", overlay)
        write_artifact(folder / "edge_alignment.png", edges)
    else:
        unavailable = title_panel(cad_preview(real, args.preview_max_side), "Overlay unavailable")
        write_artifact(folder / "registered_overlay.png", unavailable)
        write_artifact(folder / "edge_alignment.png", unavailable)
    for result in results[1:]:
        if result.matrix is not None and result is not selected:
            caption = f"{result.method.upper()} {result.model.value} | {result.state.value} diagnostic"
            overlay, _ = registered_previews(cad, real, foreground, result.matrix, 900, caption)
            write_artifact(folder / f"diagnostic_{result.method}_{result.model.value}.png", overlay)
    if args.full_resolution_overlay and selected is not None:
        overlay, _ = registered_previews(cad, real, foreground, selected.matrix, None,
                                         "Accepted global fit | native pixel grid")
        write_artifact(folder / "registered_overlay_full.png", overlay.crop((0, 28, overlay.width, overlay.height)))
    rows, reference_time, projection_time = _export_projections(
        folder, dataset, sample, cad, real, stencil, valid, selected, args)
    coverage = dict(Counter(row["visibility"] for row in rows))
    summary = [f"{folder.name} | {state.value}",
               f"Selected: {selected.method} {selected.model.value}" if selected else "Selected: none",
               f"Projected coverage: {coverage}" if rows else "No component masks were projected"]
    for result in results:
        metrics = result.metrics
        residual = f", RMSE {metrics.inlier_error.rmse_px:.2f} px" if metrics.inlier_error else ""
        summary.append(f"{result.method} / {result.model.value}: {result.state.value} | "
                       f"{metrics.inliers}/{metrics.accepted_matches} inliers{residual}")
    write_artifact(folder / "registration_quality.png", quality_panel(summary))
    elapsed = perf_counter() - started
    write_artifact(folder / "registration.json", {
        "assembly_id": sample.id, "photo_variant_id": variant.id if variant else None,
        "state": state, "selected": {"method": selected.method, "model": selected.model} if selected else None,
        "reason": None if selected else "No non-identity registration passed the quality gates.",
        "landmarks": str(args.landmarks) if args.landmarks else None,
        "configuration": asdict(config), "manual_quality_gates": asdict(manual_config.gates),
        "real_feature_roi_xyxy": args.real_roi,
        "attempts": [_serial_result(result) for result in results],
        "opencv_threads": args.opencv_threads,
        "timings": {"methods": timings, "reference_seconds": reference_time,
                    "projection_seconds": projection_time, "total_seconds": elapsed},
        "projection_visibility_counts": coverage,
    })
    print(f"{folder.name}: {state.value} | "
          f"{selected.method}/{selected.model.value}" if selected else
          f"{folder.name}: {state.value} | no accepted transform")
    print(f"{len(results)} attempts | {len(rows)} component rows | total {elapsed:.3f} s | "
          f"projection {projection_time:.3f} s | {folder}")
    return selected is not None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/dataset_manifest.json"))
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--assembly", required=True)
    parser.add_argument("--photo-variant")
    parser.add_argument("--method", choices=("compare", "identity", "manual", "sift", "orb"),
                        default="compare")
    parser.add_argument("--model", choices=("auto", *(model.value for model in Model)), default="auto")
    parser.add_argument("--landmarks", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/registration"))
    parser.add_argument("--feature-max-side", type=int, default=1600)
    parser.add_argument("--feature-count", type=int, default=3500)
    parser.add_argument("--opencv-threads", type=int, default=4)
    parser.add_argument("--preview-max-side", type=int, default=1400)
    parser.add_argument("--real-roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--no-mutual", action="store_true")
    parser.add_argument("--min-alpha", type=int, default=255)
    parser.add_argument("--ransac-threshold", type=float, default=8)
    parser.add_argument("--min-inliers", type=int, default=10)
    parser.add_argument("--manual-min-inliers", type=int, default=4)
    parser.add_argument("--min-inlier-ratio", type=float, default=0.50)
    parser.add_argument("--max-inlier-rmse", type=float, default=8)
    parser.add_argument("--min-spatial-coverage", type=float, default=0.10)
    parser.add_argument("--min-valid-coverage", type=float, default=0.85)
    parser.add_argument("--max-held-out-rmse", type=float, default=25)
    parser.add_argument("--write-masks", action="store_true")
    parser.add_argument("--full-resolution-overlay", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.opencv_threads < 1:
            raise ValueError("OpenCV threads must be positive")
        cv2.setNumThreads(args.opencv_threads)
        if args.preview_max_side < 64:
            raise ValueError("Preview maximum side must be at least 64")
        config = RegistrationConfig(
            args.ransac_threshold, args.feature_max_side, args.feature_count,
            args.ratio, not args.no_mutual, args.min_alpha,
            QualityGates(args.min_inliers, args.min_inlier_ratio, args.max_inlier_rmse,
                         args.min_spatial_coverage, args.min_valid_coverage, args.max_held_out_rmse),
        )
        dataset = Dataset.from_manifest(args.manifest, args.dataset_root)
        sample = next((item for item in dataset.manifest.assemblies if item.id == args.assembly), None)
        if sample is None:
            raise ValueError(f"Unknown assembly: {args.assembly!r}")
        variant = None
        if args.photo_variant is not None:
            variant = next((item for item in dataset.manifest.variants if item.id == args.photo_variant), None)
            if variant is None or variant.assembly_id != sample.id:
                raise ValueError("Photo variant must have a configured association with the assembly")
        folder = _destination(args, dataset, sample, variant)
        return 0 if run(args, dataset, sample, variant, folder, config) else 2
    except (ValueError, OSError) as error:
        print(f"Registration could not run: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
