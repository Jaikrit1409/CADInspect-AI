"""Run a classical CV component evidence baseline on local CAD/photo inputs."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
import math
from pathlib import Path
import re
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.change_detection import ChangeConfig, change_for_component, compare_photos
from cadinspect.components import CropPadding, extract_components
from cadinspect.config import read_json, require_fields
from cadinspect.dataset import Dataset
from cadinspect.detection import ComponentEvidence, DecisionConfig, RegistrationEvidence, classify
from cadinspect.features import FeatureConfig
from cadinspect.image_io import write_artifact
from cadinspect.inspection_regions import AlignmentConfig, SearchConfig, build_region, choose_approximate_alignment
from cadinspect.matching import LocalMatch, MatchConfig, competing_evidence, match_region
from cadinspect.projection import project_component
from cadinspect.registration import (
    MODEL_ORDER, LandmarkSet, MatchData, Model, QualityGates, RegistrationConfig, RegistrationState,
    alpha_valid, estimate_registration, feature_matches, load_landmarks,
)
from cadinspect.schemas import InspectionStatus
from cadinspect.visualization import (
    INSPECTION_COLORS, cad_preview, change_heatmap, contact_sheet, draw_inspection_box,
    draw_projected, edge_tile, evidence_tile, title_panel,
)


@dataclass(frozen=True)
class Settings:
    registration: RegistrationConfig = field(default_factory=RegistrationConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    matching: MatchConfig = field(default_factory=MatchConfig)
    change: ChangeConfig = field(default_factory=ChangeConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)


def load_settings(path: Path) -> Settings:
    document = read_json(path)
    sections = {
        "registration": RegistrationConfig, "alignment": AlignmentConfig, "search": SearchConfig,
        "features": FeatureConfig, "matching": MatchConfig, "change": ChangeConfig,
        "decision": DecisionConfig,
    }
    require_fields(document, ("version",), sections)
    if type(document["version"]) is not int or document["version"] != 1:
        raise ValueError("Inspection config requires version 1")
    try:
        configs = {}
        for name, cls in sections.items():
            options = document.get(name, {})
            if not isinstance(options, dict):
                raise ValueError(f"{name} settings must be an object")
            if name == "registration" and "gates" in options:
                options = {**options, "gates": QualityGates(**options["gates"])}
            configs[name] = cls(**options)
        return Settings(**configs)
    except TypeError as error:
        raise ValueError(f"Invalid inspection config: {error}") from error


def _safe_id(value):
    if (not re.fullmatch(r"[A-Za-z0-9_-]+", value)
            or re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[0-9]", value, re.IGNORECASE)):
        raise ValueError(f"Unsafe photo identifier: {value!r}")
    return value


def _valid(image, minimum):
    mask = alpha_valid(image, minimum)
    return mask if mask is not None else np.ones(image.shape[:2], dtype=bool)


def _landmarks(args, sample, variant, real, base):
    directory = args.landmarks_dir
    primary = directory / f"{_safe_id(sample.id)}.json"
    if variant is None:
        return (load_landmarks(primary), str(primary), None) if primary.is_file() else (LandmarkSet(()), None, None)
    dedicated = directory / f"{sample.id}__{_safe_id(variant.id)}.json"
    if dedicated.is_file():
        return load_landmarks(dedicated), str(dedicated), None
    if not primary.is_file() or base.shape != real.shape:
        return LandmarkSet(()), None, "No variant landmarks or matching base geometry."
    points = load_landmarks(primary)
    # Reuse only if all landmark neighborhoods are unchanged in every decoded channel.
    radius = 16
    height, width = real.shape[:2]
    for row in points.fit + points.held_out:
        x, y = map(round, row.real)
        if not (radius <= x < width-radius and radius <= y < height-radius):
            return LandmarkSet(()), None, "Base landmark neighborhoods extend outside the variant."
        window = np.s_[y-radius:y+radius+1, x-radius:x+radius+1]
        if not np.array_equal(real[window], base[window]):
            return LandmarkSet(()), None, "A base landmark neighborhood differs in the variant."
    return points, str(primary), "Base landmarks verified by exact decoded 33 x 33 neighborhoods."


def _register(cad, real, stencil, valid, points, settings):
    config = settings.registration
    foreground = stencil[:, :, 0] != 0
    cad_size, real_size = cad.shape[1::-1], real.shape[1::-1]
    kwargs = {"held_out": points.held_out, "foreground": foreground, "valid_real": valid}
    attempts = [estimate_registration(MatchData(), cad_size, real_size, Model.IDENTITY,
                                       config, method="identity", **kwargs)]
    timing = {}
    for method in ("manual", "sift", "orb"):
        if method == "manual" and not points.fit:
            continue
        if method == "manual":
            data = MatchData(points.fit)
            method_config = replace(config, gates=replace(config.gates, min_inliers=4))
        else:
            data = feature_matches(cad, real, method, config, foreground=foreground)
            data = replace(data, points=tuple(pair for pair in data.points if all(
                math.dist(pair.cad, row.cad) > 16 and math.dist(pair.real, row.real) > 16
                for row in points.held_out
            )))
            method_config = config
        timing[method] = {"feature_seconds": data.feature_seconds, "matching_seconds": data.matching_seconds}
        for model in MODEL_ORDER:
            attempts.append(estimate_registration(data, cad_size, real_size, model,
                                                 method_config, method=method, **kwargs))
    _, _, width, height = cv2.boundingRect(foreground.astype(np.uint8))
    return choose_approximate_alignment(attempts, width*height, settings.alignment), attempts, timing


def _attempt_row(attempt):
    row = asdict(attempt)
    row["matrix"] = attempt.matrix.tolist() if attempt.matrix is not None else None
    return row


def _output_folder(root, name, dataset_root):
    root = root.resolve()
    destination = (root / _safe_id(name)).resolve()
    if (destination.parent != root or destination.is_relative_to(dataset_root)
            or destination.is_relative_to(Path("data/raw").resolve())):
        raise ValueError("Inspection output must stay inside the output directory and outside raw data")
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def _export_component(folder, reference, region, rows, evidence_tiles, edge_tiles, settings, timing):
    """Export native crops and score local evidence while the reference is in memory."""
    part = reference.definition
    paths = {}
    candidate_valid = None
    local = None
    largest = max((island.area_px for island in reference.regions), default=0)
    if region is not None:
        if largest / reference.area_px < settings.matching.min_dominant_region:
            local = LocalMatch(reason="No dominant stencil island supports a reliable single translation.")
        else:
            local = match_region(region, settings.matching, settings.features)
        timing["local_features_seconds"] += local.feature_seconds
        timing["local_search_seconds"] += local.search_seconds
        if local.best is not None:
            dx, dy = local.best.displacement_xy
            x, y = region.mask_origin_xy
            h, w = region.expected_mask.shape
            valid_candidate = region.valid_mask[y+dy:y+dy+h, x+dx:x+dx+w]
            candidate_valid = float(valid_candidate[region.expected_mask].mean())
        prefix = f"stencil_{part.stencil_value:03d}"
        paths = {key: f"{prefix}_{key}.png" for key in ("cad_reference", "real_context", "valid_alpha", "expected_mask")}
        write_artifact(folder / paths["cad_reference"], Image.fromarray(reference.cad_crop))
        write_artifact(folder / paths["real_context"], Image.fromarray(region.real_crop))
        write_artifact(folder / paths["valid_alpha"], Image.fromarray(region.valid_mask))
        write_artifact(folder / paths["expected_mask"], Image.fromarray(region.expected_mask))
        # Keep previews small and cap costly edge rendering for the display copies.
        cad_small = np.asarray(cad_preview(region.cad_aligned_crop, 360))
        real_small = np.asarray(cad_preview(region.real_crop, 360))
        alpha_small = cv2.resize(region.valid_mask.astype(np.uint8), real_small.shape[1::-1],
                                 interpolation=cv2.INTER_NEAREST) != 0
        label = f"{part.stencil_value:03d} {part.name}"
        edge_tiles[part.stencil_value] = edge_tile(label, cad_small, real_small, alpha_small)
        evidence_tiles[part.stencil_value] = (cad_small, real_small, alpha_small)
    rows[part.stencil_value] = paths
    return local, candidate_valid, largest


def inspect_photo(args, settings, dataset, sample, variant, folder):
    start = perf_counter()
    timing = dict.fromkeys(("registration_seconds", "photo_comparison_seconds", "projection_seconds",
                            "local_features_seconds", "local_search_seconds", "classification_seconds"), 0.)
    cad, cad_meta = dataset.load_sample_image(sample, "cad")
    stencil, stencil_meta = dataset.load_sample_image(sample, "mask")
    real, real_meta = (dataset.load_variant_image(variant) if variant else dataset.load_sample_image(sample, "real"))
    if cad_meta.size != stencil_meta.size:
        raise ValueError("CAD/mask dimensions differ")
    base = dataset.load_sample_image(sample, "real")[0] if variant else None
    valid = _valid(real, settings.registration.min_alpha)
    points, source, variant_note = _landmarks(args, sample, variant, real, base)
    started = perf_counter()
    alignment, attempts, registration_timings = _register(cad, real, stencil, valid, points, settings)
    timing["registration_seconds"] = perf_counter() - started
    selected = alignment.result
    reg = RegistrationEvidence(selected.method if selected else None, selected.model if selected else None,
                               alignment.held_out_rmse_px, alignment.held_out_count,
                               alignment.held_out_hull_fraction, alignment.sparse, selected is not None)
    fit = replace(selected, state=RegistrationState.ACCEPTED) if selected is not None else None
    aligned_cad = None
    if fit is not None:
        aligned_cad = cad if fit.model is Model.IDENTITY and real_meta.size == cad_meta.size else cv2.warpPerspective(
            cad, fit.matrix, real_meta.size, flags=cv2.INTER_LINEAR)

    change = None
    if args.compare_variants and variant:
        started = perf_counter()
        change = compare_photos(base, real, _valid(base, settings.registration.min_alpha), valid, settings.change)
        timing["photo_comparison_seconds"] = perf_counter() - started
        write_artifact(folder / "change_heatmap.png", change_heatmap(real, change))
        if change.changes is not None:
            write_artifact(folder / "change_mask.png", Image.fromarray(change.changes))
    del base
    photo_canvas = cad_preview(real, args.preview_max_side)
    cad_canvas = cad_preview(cad, args.preview_max_side)
    expected = photo_canvas.copy()
    boxes = photo_canvas.copy()
    local_canvas = photo_canvas.copy()
    evidences, files, tiles, edges = [], {}, {}, {}
    parts = dataset.load_components(sample)
    for reference in extract_components(sample.id, cad, stencil, parts, CropPadding()):
        started = perf_counter()
        projected = project_component(reference, fit, valid, allow_identity=True) if fit is not None else None
        region = (build_region(projected, real, aligned_cad, valid, alignment, settings.search)
                  if projected is not None else None)
        timing["projection_seconds"] += perf_counter() - started
        local, candidate_valid, largest = _export_component(
            folder, reference, region, files, tiles, edges, settings, timing)
        warnings = reference.warnings + alignment.reasons
        if projected is not None and (projected.clipped_px or projected.invalid_alpha_px):
            warnings += (f"Projected support clips {projected.clipped_px} pixels and overlaps "
                         f"{projected.invalid_alpha_px} invalid alpha pixels.",)
        if projected is not None:
            draw_projected(expected, boxes, projected)
        part = reference.definition
        coverage = None
        if projected is not None and projected.area_px + projected.clipped_px:
            coverage = projected.valid_area_px / (projected.area_px + projected.clipped_px)
        evidences.append(ComponentEvidence(
            sample.id, folder.name, part.stencil_value, part.name, part.node_id,
            reference.area_px, reference.bbox_xyxy_exclusive, reference.crop_origin_xy,
            largest, reference.region_count, projected.bbox_xyxy_exclusive if projected else None,
            region.search_bbox if region else None, region.shift_radius_px if region else None,
            projected.visibility if projected else None, coverage, candidate_valid, reg, local,
            change=change_for_component(change, projected) if change is not None and projected is not None else None,
            warnings=warnings,
            projected_area_px=projected.area_px if projected is not None else None,
            valid_projected_px=projected.valid_area_px if projected is not None else None,
            alpha_invalid_px=projected.invalid_alpha_px if projected is not None else None,
            clipped_px=projected.clipped_px if projected is not None else None,
        ))
        del reference, projected, region
    started = perf_counter()
    competing = competing_evidence({row.stencil_value: row.match for row in evidences if row.match is not None})
    classified = [(evidence, classify(evidence, settings.decision))
                  for row in evidences
                  for evidence in (replace(row, competing_stencils=competing.get(row.stencil_value, ())),)]
    timing["classification_seconds"] = perf_counter() - started
    statuses = Counter(decision.status for _, decision in classified)
    contact = []
    rows = []
    for row, decision in classified:
        name = f"{row.stencil_value:03d}"
        status_color = INSPECTION_COLORS[decision.status]
        draw_inspection_box(photo_canvas, row.expected_bbox, real_meta.size, status_color)
        draw_inspection_box(cad_canvas, row.cad_bbox, cad_meta.size, status_color)
        draw_inspection_box(local_canvas, row.search_bbox, real_meta.size, "#8298aa")
        if row.match is not None and row.match.best is not None:
            draw_inspection_box(local_canvas, row.match.best.bbox, real_meta.size, "#74e4ed",
                                name if args.labels else None)
        preview = tiles.get(row.stencil_value)
        contact.append(evidence_tile(f"{name} {row.name}", decision.status, *(preview or (None, None))))
        payload = asdict(row)
        payload["decision"] = asdict(decision)
        payload["artifacts"] = files[row.stencil_value]
        if row.expected_bbox is not None:
            payload["expected_mask_origin_xy"] = row.expected_bbox[:2]
        if row.search_bbox is not None:
            payload["real_context_origin_xy"] = row.search_bbox[:2]
        rows.append(payload)

    summary_text = " | ".join(f"{status.value}: {statuses[status]}" for status in InspectionStatus)
    write_artifact(folder / "inspection_overlay_real.png", title_panel(photo_canvas, "Provisional CV | " + summary_text))
    write_artifact(folder / "inspection_overlay_cad.png", title_panel(cad_canvas, "Provisional CV | CAD references"))
    write_artifact(folder / "expected_regions.png", title_panel(expected, "Expected CAD regions | stencil colors"))
    write_artifact(folder / "expected_boxes.png", title_panel(boxes, "Expected CAD bounding boxes | stencil colors"))
    write_artifact(folder / "local_matches.png", title_panel(local_canvas, "Search: slate | best candidate: cyan"))
    write_artifact(folder / "evidence_contact_sheet.png", contact_sheet(contact))
    write_artifact(folder / "edge_comparison.png", contact_sheet(list(edges.values())))
    write_artifact(folder / "component_evidence.json", {"coordinate_system": "native xyxy exclusive", "components": rows})
    comparisons = None
    if change is not None:
        comparisons = {
            "alignment": asdict(change.alignment), "valid_fraction": change.valid_fraction,
            "photometric_gain": change.photometric_gain, "photometric_offset": change.photometric_offset,
            "regions": [asdict(item) for item in change.regions],
            "changed_px": int(change.changes.sum()) if change.changes is not None else None,
            "edge_changed_px": int(change.edge_changes.sum()) if change.edge_changes is not None else None,
            "appearance_note": change.appearance_note,
        }
    available = [row.match.best for row in evidences if row.match is not None and row.match.best is not None]
    statistics = {
        "definitions": len(rows), "cad_visible": sum(row.cad_area_px > 0 for row in evidences),
        "assessable_references": sum(row.expected_bbox is not None and bool(row.valid_fraction) for row in evidences),
        "matches_with_candidates": len(available),
        "candidates_evaluated": sum(row.match.evaluated_candidates for row in evidences if row.match is not None),
        "ambiguous_matches": sum(bool(row.competing_stencils or row.match is not None and row.match.ambiguous)
                                 for row, _ in classified),
        "invalid_regions": sum(bool(row.alpha_invalid_px or row.clipped_px)
                               or row.cad_area_px > 0 and row.expected_bbox is None for row in evidences),
        "below_expected_validity_gate": sum(row.expected_bbox is not None and
                                            (row.valid_fraction is None
                                             or row.valid_fraction < settings.decision.min_valid_fraction)
                                            for row in evidences),
        "edge_score_median": float(np.median([item.edge_similarity for item in available])) if available else None,
        "displacement_median_px": float(np.median([math.hypot(*item.displacement_xy) for item in available]))
                                  if available else None,
    }
    timing["total_seconds"] = perf_counter() - start
    write_artifact(folder / "inspection.json", {
        "assembly_id": sample.id, "photo_id": folder.name, "variant_id": variant.id if variant else None,
        "variant_association_evidence": variant.association_evidence if variant else None,
        "image_dimensions_wh": {"cad": cad_meta.size, "real": real_meta.size},
        "classification": "provisional heuristic evidence",
        "status_counts": {status.value: statuses[status] for status in InspectionStatus},
        "statistics": statistics, "registration": asdict(reg), "registration_reasons": alignment.reasons,
        "landmarks": source, "variant_landmark_check": variant_note,
        "cad_to_real_matrix": fit.matrix.tolist() if fit is not None else None,
        "registration_attempts": [_attempt_row(item) for item in attempts],
        "registration_feature_timings": registration_timings,
        "change_comparison": comparisons, "timings": timing, "settings": asdict(settings),
    })
    print(f"{folder.name}: {reg.model or 'no alignment'} | {summary_text} | "
          f"{len(available)} matches | {timing['total_seconds']:.3f}s", flush=True)
    return selected is not None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/dataset_manifest.json"))
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/inspection_cv.json"))
    parser.add_argument("--landmarks-dir", type=Path, default=Path("configs/landmarks"))
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--assembly")
    select.add_argument("--photo")
    select.add_argument("--all", action="store_true")
    parser.add_argument("--compare-variants", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/inspection_cv"))
    parser.add_argument("--feature-max-side", type=int)
    parser.add_argument("--search-radius", type=int)
    parser.add_argument("--preview-max-side", type=int, default=1300)
    parser.add_argument("--opencv-threads", type=int, default=4)
    parser.add_argument("--labels", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.preview_max_side < 64 or args.opencv_threads < 1:
            raise ValueError("Preview size must be at least 64 and OpenCV threads must be positive")
        cv2.setNumThreads(args.opencv_threads)
        settings = load_settings(args.config)
        if args.feature_max_side is not None:
            settings = replace(settings, registration=replace(
                settings.registration, feature_max_side=args.feature_max_side))
        if args.search_radius is not None:
            settings = replace(settings, search=replace(settings.search, max_shift_px=args.search_radius))
        dataset = Dataset.from_manifest(args.manifest, args.dataset_root)
        cases = []
        for sample in dataset.manifest.assemblies:
            candidates = [(sample.id, None)] + [(f"{sample.id}__{variant.id}", variant)
                for variant in dataset.manifest.variants if variant.assembly_id == sample.id]
            for photo_id, variant in candidates:
                if (args.all or args.assembly == sample.id or args.photo == photo_id
                        or variant is not None and args.photo == variant.id):
                    cases.append((sample, variant, _output_folder(args.output_dir, photo_id, dataset.manifest.root)))
        if not cases:
            raise ValueError("No configured photos match the selection")
        if len({folder for _, _, folder in cases}) != len(cases):
            raise ValueError("Photo identifiers resolve to the same output path")
        results = [inspect_photo(args, settings, dataset, *case) for case in cases]
        return 0 if all(results) else 2
    except (ValueError, OSError) as error:
        print(f"Inspection failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
