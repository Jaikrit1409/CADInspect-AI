"""Generate automatic site predictions, then evaluate verified development coordinates."""
from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.component_taxonomy import ComponentFamily, classify_name
from cadinspect.local_registration import LocalConfig, refine, warp_stencil
from cadinspect.structural_matching import inspect_structure
from scripts.evaluate_localization import BOX, CENTER, box_center, candidates, measure, validate
from scripts.prepare_localization_review import DEST, OUTPUTS, RAW, ROOT, read, write
from scripts.run_dinov2_pilot import peak_working_set

METHODS = ("identity", "registration", "classical_cv", "dinov2_448", "local")
HARDWARE = {ComponentFamily.BOLT_OR_SCREW, ComponentFamily.NUT, ComponentFamily.WASHER}


def pixels(path):
    with Image.open(path) as image:
        return np.array(image)


def alpha(image):
    return image[:, :, 3] == 255 if image.ndim == 3 and image.shape[2] == 4 else np.ones(image.shape[:2], bool)


def window(center, half, size):
    x, y = map(round, center)
    width, height = size
    return max(0, x-half), max(0, y-half), min(width, x+half+1), min(height, y+half+1)


def native_crop(photo, cad, stencil, matrix, bounds):
    x0, y0, x1, y1 = bounds
    size = (x1-x0, y1-y0)
    transform = np.array([[1., 0., -x0], [0., 1., -y0], [0., 0., 1.]]) @ matrix
    warp = lambda array, mode: cv2.warpPerspective(array, transform, size, flags=mode)
    valid = warp(alpha(cad).astype(np.float32), cv2.INTER_LINEAR) >= .999
    cad_crop = warp(cad[:, :, :3], cv2.INTER_LINEAR)
    mask = warp(stencil.astype(np.uint8), cv2.INTER_NEAREST) != 0
    photo_crop = photo[y0:y1, x0:x1]
    return cad_crop, photo_crop, mask, valid, alpha(photo_crop)


def predict(case, assets, deep, registration_reports, config, use_dino):
    started = perf_counter()
    identifier = case["component_id"]
    photo_id, stencil_id = identifier.rsplit("--", 1)
    assembly_id = photo_id.split("__")[0]
    _, baselines = candidates(case, OUTPUTS, {}, deep)
    points = {k: baselines[k][0] for k in METHODS[:-1]}
    points["local"] = None
    reg = registration_reports[photo_id]
    selected = reg.get("selected") or {}
    matrix = next((r["matrix"] for r in reg["attempts"] if r["method"] == selected.get("method")
                   and r["model"] == selected.get("model")), None)
    projected_box = baselines["registration"][1]
    anchor = points["registration"]
    result = {"component_id": identifier, "centers_xy": points, "expected_box": projected_box,
              "local": {"reason": "global_initialization_unavailable", "ambiguous": False}}
    cv_rows = read(OUTPUTS / "inspection_cv" / photo_id / "component_evidence.json")["components"]
    cv_match = next((r.get("match") for r in cv_rows if r["stencil_value"] == int(stencil_id)), None) or {}
    result["classical_ambiguous"] = cv_match.get("ambiguous")
    if matrix is None or anchor is None:
        result["runtime_seconds"] = perf_counter() - started
        return result
    cad, labels = assets[assembly_id]
    stencil = labels == int(stencil_id)
    photo = assets[photo_id, "photo"]
    if list(photo.shape[:2][::-1]) != case["image_size_wh"]:
        raise ValueError(f"Photo dimensions differ for {identifier}")
    width, height = np.subtract(projected_box[2:], projected_box[:2])
    diameter = float(np.sqrt(width * height))
    half = min(config.crop_half_limit_px, max(110, int(.95 * max(width, height)) + config.radius_px + 24))
    bounds = window(anchor, half, case["image_size_wh"])
    origin = np.array(bounds[:2])
    cad_crop, photo_crop, mask, valid_cad, valid_photo = native_crop(photo, cad, stencil, np.array(matrix), bounds)
    photo_center = points["dinov2_448"]
    dino_offset = np.asarray(photo_center) - anchor if use_dino and photo_center is not None else None
    if dino_offset is not None and np.linalg.norm(dino_offset) > config.radius_px:
        dino_offset = None
    result["dino_used"] = dino_offset is not None
    local = refine(cad_crop, photo_crop, mask, valid_cad, valid_photo, np.asarray(anchor)-origin,
                   diameter, hardware=classify_name(case["name"]) in HARDWARE,
                   dino_offset=dino_offset, config=config)
    for row in (local, local.get("best"), local.get("runner_up"), *local.get("rims", [])):
        if row and row.get("center_xy") is not None:
            row["center_xy"] = (np.asarray(row["center_xy"]) + origin).tolist()
    points["local"] = local["center_xy"]
    result.update(local=local, origin_xy=origin.tolist(), runtime_seconds=perf_counter() - started)
    return result


def evidence(case, images, initial, target):
    if images is None or target is None:
        return {"state": "unavailable"}
    photo, mask, valid, origin = images
    stencil = warp_stencil(mask, np.asarray(initial)-origin, np.asarray(target)-origin, 1.)
    row = inspect_structure(case["name"], photo, stencil, valid, radius=0)
    return {"state": "extracted", "cue": row.cue_summary, "ambiguous": row.ambiguous,
            "boundary_coverage": row.boundary.coverage if row.boundary else None,
            "weakest_quadrant": row.boundary.weakest_quadrant_coverage if row.boundary else None,
            "component_candidates": len(row.component_candidates),
            "mounting_candidates": len(row.mounting_candidates),
            "valid_fraction": row.alpha_valid_fraction}


def overlay(path, case, photo, prediction, center):
    anchor = prediction["centers_xy"]["registration"] or center
    x, y, u, v = window(anchor, 220, case["image_size_wh"])
    crop = Image.fromarray(photo[y:v, x:u]).convert("RGB")
    canvas = Image.new("RGB", (max(575, crop.width), crop.height + 125), "#16202a")
    canvas.paste(crop, (0, 32))
    draw = ImageDraw.Draw(canvas)
    draw.text((9, 8), case["component_id"] + " | diagnostic only", fill="white")
    colors = ("#ffa74d", "#19dcff", "#ff72dd", "#b0b6ff", "#7cff5e", "#ffffff")
    for i, (label, point) in enumerate([*prediction["centers_xy"].items(), ("verified", center)]):
        tone = colors[i]
        if point is not None:
            a, b = point[0]-x, point[1]-y+32
            if 0 <= a < crop.width and 32 <= b < 32+crop.height:
                radius = 5+i*2
                draw.ellipse((a-radius, b-radius, a+radius, b+radius), outline=tone, width=2)
        display = "unavailable" if point is None else f"{point[0]:.1f}, {point[1]:.1f}"
        draw.text((8+280*(i//3), crop.height+40+24*(i%3)), f"{label}  {display}", fill=tone)
    canvas.save(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=DEST / "reviewed_annotations.json")
    parser.add_argument("--index", type=Path, default=DEST / "review_index.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/local_registration.json")
    parser.add_argument("--output", type=Path, default=OUTPUTS / "step7c/local_registration")
    parser.add_argument("--without-dino", action="store_true")
    args = parser.parse_args()
    started = perf_counter()
    cv2.setNumThreads(4)
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUTS):
        parser.error("Output must be under outputs/")
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "overlays"
    figures.mkdir(exist_ok=True)
    cases = {r["component_id"]: r for r in read(args.index)["entries"]}
    config = LocalConfig(**read(args.config))
    manifest = read(ROOT / "configs/dataset_manifest.json")
    assets = {}
    for entry in manifest["assemblies"]:
        mask = pixels(RAW / entry["mask"])
        assets[entry["id"]] = (pixels(RAW / entry["cad"]), mask[:, :, 0] if mask.ndim == 3 else mask)
    for case in cases.values():
        photo_id = case["component_id"].rsplit("--", 1)[0]
        key = (photo_id, "photo")
        if key not in assets:
            assets[key] = pixels(args.index.parent / case["photo"])
    reports = {}
    for key in assets:
        if isinstance(key, tuple):
            photo_id = key[0]
            reports[photo_id] = read(OUTPUTS / "registration" / photo_id / "registration.json")
    dino_file = OUTPUTS / "step7a/dinov2/pilot_results.json"
    deep = ({r["component_id"]: next((v["cad_to_photo"] for v in r["resolutions"] if v["input_cap"] == 448), {})
             for r in read(dino_file)["cases"]} if dino_file.is_file() else {})
    predictions = {}
    for identifier, case in cases.items():
        prediction = predict(case, assets, deep, reports, config, not args.without_dino)
        predictions[identifier] = prediction
    write(output / "automatic_predictions.json", {"entries": list(predictions.values()),
                                                  "config": asdict(config), "dino_enabled": not args.without_dino})

    # Annotation input is read only after the automatic predictions are written.
    annotations = validate(read(args.annotations), cases)
    evaluated = []
    for identifier, ann in annotations.items():
        if not ann.get("localization_verified") or ann.get(CENTER) is None:
            continue
        case, pred = cases[identifier], predictions[identifier]
        photo_id, stencil_id = identifier.rsplit("--", 1)
        photo = assets[photo_id, "photo"]
        points = pred["centers_xy"]
        metrics = {m: measure(ann | {BOX: None}, points[m], None, pred["expected_box"]) for m in METHODS}
        for m in METHODS:
            metrics[m]["center_xy"] = points[m]
        context = None
        if points["registration"] is not None:
            # Reuse the same source and bounds for the three fixed-center recognition probes.
            # Expand only this diagnostic crop if the oracle site lies outside the automatic crop.
            anchor = points["registration"]
            max_distance = max(abs(a-b) for a,b in zip(anchor, ann[CENTER]))
            box_half = max(b-a for a,b in zip(pred["expected_box"][:2], pred["expected_box"][2:])) / 2
            half = int(box_half + max_distance + config.radius_px + 24)
            bounds = window(anchor, half, case["image_size_wh"])
            cad, labels = assets[photo_id.split("__")[0]]
            reg = reports[photo_id]
            selected = reg["selected"]
            matrix = next(r["matrix"] for r in reg["attempts"] if
                          (r["method"], r["model"]) == (selected["method"], selected["model"]))
            _, crop, mask, _, valid = native_crop(photo, cad, labels == int(stencil_id), np.array(matrix), bounds)
            context = crop, mask, valid, np.array(bounds[:2])
        manual = ann[CENTER]
        refined_error = metrics["local"]["error_px"]
        evaluated.append({
            "component_id": identifier, "annotated_center_xy": manual, "reviewed_status": ann["status"],
            "methods": metrics, "local_ambiguity": pred["local"]["ambiguous"],
            "classical_ambiguity": pred["classical_ambiguous"], "local_state": pred["local"]["reason"],
            "local_minus_baseline_error_px": {m: refined_error - metrics[m]["error_px"] if
                refined_error is not None and metrics[m]["error_px"] is not None else None for m in METHODS[:-1]},
            "recognition_diagnostic": {
                "global_projection": evidence(case, context, points["registration"], points["registration"]),
                "automatic_refinement": evidence(case, context, points["registration"], points["local"]),
                "oracle_human_center": evidence(case, context, points["registration"], manual),
            },
        })
        overlay(figures / f"{identifier}.png", case, photo, pred, manual)
    summary = {}
    for method in METHODS:
        errors = [r["methods"][method]["error_px"] for r in evaluated if r["methods"][method]["error_px"] is not None]
        summary[method] = {"coverage": len(errors), "verified_sites": len(evaluated),
                           "mean_px": mean(errors) if errors else None,
                           "median_px": median(errors) if errors else None,
                           "maximum_px": max(errors) if errors else None}
    paired = {}
    for method in METHODS[:-1]:
        deltas = [r["local_minus_baseline_error_px"][method] for r in evaluated
                  if r["local_minus_baseline_error_px"][method] is not None]
        paired[method] = {"count": len(deltas), "mean_local_minus_baseline_px": mean(deltas) if deltas else None}
    report = {"interpretation": "Development diagnostics only. Oracle results are separate.",
              "annotation_sha256": sha256(args.annotations.read_bytes()).hexdigest(),
              "bbox_iou": "unavailable", "verified_count": len(evaluated), "entries": evaluated,
              "summary": summary, "paired_comparison": paired, "automatic_runtime_seconds": sum(p["runtime_seconds"] for p in predictions.values()),
              "runtime_seconds": perf_counter() - started, "peak_working_set_bytes": peak_working_set()}
    write(output / "evaluation.json", report)
    print(f"{len(evaluated)} verified sites | {report['runtime_seconds']:.2f} s | {report['peak_working_set_bytes']} bytes peak")
    print(summary)


if __name__ == "__main__":
    main()
