"""Offline, annotation-blind CAD-guided crops and Grounding DINO localization."""
import argparse
from collections import Counter
from hashlib import sha256
from math import ceil, dist, floor, sqrt
import os
from statistics import median
from time import perf_counter

from PIL import Image, ImageDraw, ImageStat

from scripts import grounding_dino_smoke as smoke
from scripts.evaluate_grounding_dino_pilot import area, center, overlap, read, validate

ROOT = smoke.ROOT
OUT = ROOT / "outputs/step7f/native_localization"
FROZEN = ROOT / "outputs/step7d/hybrid_corrected/inspection.json"
REVIEW = ROOT / "outputs/step7c/annotation"
CONFIG = {
    "revision": smoke.REVISION, "box_threshold": .30, "text_threshold": .25, "device": "cpu",
    "prompt": "hexagonal metal nut. metal bolt head. screw. circular metal washer. empty mounting hole.",
    "scale_multipliers": {"tight": 1.5, "medium": 2.5, "wide": 4.0},
    "crop_side_min_px": {"tight": 96, "medium": 144, "wide": 192},
    "crop_side_max_px": 1024, "minimum_alpha": .85, "minimum_footprint_px": 4,
    "maximum_forwards": 60, "center_guard_in_diameters": .55, "max_crop_coverage": .80,
    "dimension_ratio_range": [.30, 1.80], "max_aspect_factor": 2.5,
    "duplicate_iou": .50, "duplicate_center_in_diameters": .22, "minimum_scale_support": 2,
}
FIRST_CASES = ("TestCase2--030", "TestCase2--028", "AI_sample_CAD--010", "AI_sample_CAD__TestImage--024")


def crop_bounds(point, footprint, size, scale):
    side = min(CONFIG["crop_side_max_px"], max(CONFIG["crop_side_min_px"][scale],
               ceil(max(footprint)*CONFIG["scale_multipliers"][scale])))
    x, y = point
    return [max(0, floor(x-side/2)), max(0, floor(y-side/2)),
            min(size[0], floor(x-side/2)+side), min(size[1], floor(y-side/2)+side)]


def alpha_tile(image, bounds):
    crop = image.crop(bounds).convert("RGBA")
    valid = crop.getchannel("A").point(lambda p: 255 if p == 255 else 0)
    fraction = ImageStat.Stat(valid).mean[0]/255
    rgb = crop.convert("RGB")
    if fraction < 1:
        rgb = Image.composite(rgb, Image.new("RGB", crop.size, (128, 128, 128)), valid)
    return rgb, valid, fraction


def footprint_for(row, geometry):
    location = row["localization"]
    if location["ambiguous"] or location["center_xy"] is None or geometry["ambiguous"]:
        return None
    if location["method"] != "guarded_identity":
        return None
    x, y, u, v = geometry["clusters"][0]["box"]
    if min(u-x, v-y) < CONFIG["minimum_footprint_px"]:
        return None
    return [u-x, v-y]


def prepare():
    rows = {r["component_id"]: r for r in read(FROZEN)["records"]}
    geoms = {(g["assembly"], g["stencil"]): g for g in
             read(ROOT/"outputs/step7d/dominant_stencil/region_inventory.json")["entries"]}
    inventory, crops = {}, {}
    index = read(REVIEW/"review_index.json")["entries"]
    if len(index) != 24 or Counter(r["group"] for r in index) != {"reviewed": 6, "pilot": 14, "comparison": 4}:
        raise ValueError("Unexpected indexed population")
    for case in index:
        key = case["component_id"]
        row = rows[key]
        loc = row["localization"]
        geom = geoms[row["assembly_id"], row["stencil_value"]]
        point = loc["center_xy"]
        footprint = footprint_for(row, geom)
        state, reason = "eligible", None
        sizes = row["image_size_wh"]
        if row["final_status"] == "NOT_ASSESSABLE":
            state, reason = "not_assessable", "Frozen source visibility or assessment limit"
        elif footprint is None:
            state, reason = "blocked", "Guarded native footprint unavailable, ambiguous or too small"
        planned = {}
        if state == "eligible":
            with Image.open(smoke.RAW.parent / row["photo_path"]) as image:
                if list(image.size) != sizes:
                    raise ValueError(f"Source image dimensions differ for {key}")
                rgba = image.convert("RGBA")
                if rgba.getpixel(tuple(map(int, point)))[3] != 255:
                    state, reason = "blocked", "Guarded center has invalid alpha"
                else:
                    for scale in CONFIG["scale_multipliers"]:
                        box = crop_bounds(point, footprint, sizes, scale)
                        if any(record["bounds_xyxy"] == box for record in planned.values()):
                            continue
                        _, _, fraction = alpha_tile(rgba, box)
                        if fraction >= CONFIG["minimum_alpha"]:
                            planned[f"{key}/{scale}"] = {
                                "component_id": key, "scale": scale, "photo_path": row["photo_path"],
                                "bounds_xyxy": box, "native_origin_xy": box[:2], "image_size_wh": sizes,
                                "valid_fraction": fraction, "method": loc["method"],
                                "component_footprint_wh": footprint,
                            }
                    if len(planned) < CONFIG["minimum_scale_support"]:
                        state, reason = "blocked", "Fewer than two distinct alpha-valid crop scales"
                        planned.clear()
        inventory[key] = {"group": case["group"], "family": row["family"], "state": state, "reason": reason,
                          "guarded_xy": point, "photo_id": row["photo_id"], "photo_path": row["photo_path"],
                          "footprint_wh": footprint, "stencil_area_px": geom["area_px"],
                          "stencil_region_count": len(geom["regions"]),
                          "dominant_cluster": (geom.get("clusters") or [None])[0],
                          "guarded_alternatives": loc["alternatives"], "planned_crops": list(planned)}
        crops.update(planned)
    if len(crops) > CONFIG["maximum_forwards"]:
        raise ValueError("Planned inference exceeds budget")
    for name, data in (("case_inventory", inventory), ("crop_manifest", crops), ("experiment_config", CONFIG)):
        smoke.write_json(OUT/f"{name}.json", data)
    return inventory, crops


def write_atomic(path, value):
    temp = path.with_suffix(".tmp")
    smoke.write_json(temp, value)
    temp.replace(path)


def run_model(crops, subset):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    path = OUT/"native_predictions.json"
    fingerprint = sha256(repr((CONFIG, crops)).encode()).hexdigest()
    result = read(path) if path.exists() else {"fingerprint": fingerprint, "runs": {}, "sessions": []}
    if result["fingerprint"] != fingerprint:
        raise ValueError("Cached predictions have different crop or experiment provenance")
    pending = [k for k,v in crops.items() if (not subset or v["component_id"] in FIRST_CASES)
               and result["runs"].get(k, {}).get("state") != "completed"]
    if sum(s["attempts"] for s in result["sessions"])+len(pending) > CONFIG["maximum_forwards"]:
        raise ValueError("Execution would exceed the forward budget")
    if not pending:
        return result
    started = perf_counter()
    torch.set_num_threads(6)
    processor = AutoProcessor.from_pretrained(smoke.MODEL, local_files_only=True, trust_remote_code=False, use_fast=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        smoke.MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        disable_custom_kernels=True).eval()
    session = {"planned": len(pending), "attempts": 0, "failures": 0, "wall_seconds": 0,
               "peak_working_set_bytes": 0}
    result["sessions"].append(session)
    for key in pending:
        crop = crops[key]
        session["attempts"] += 1
        try:
            with Image.open(smoke.RAW.parent/crop["photo_path"]) as image:
                tile, _, _ = alpha_tile(image, crop["bounds_xyxy"])
            src = (smoke.RAW.parent/crop["photo_path"]).relative_to(smoke.RAW)
            _, run = smoke.infer(torch, model, processor, (key, src, crop["bounds_xyxy"], crop["method"]), "cpu",
                                 prompt=CONFIG["prompt"], prepared_tile=tile)
            run["original_size_wh"] = list(run["original_size_wh"])
            run["input_crop_size_wh"] = list(run["input_crop_size_wh"])
            validate(run, CONFIG["box_threshold"])
            result["runs"][key] = {"state": "completed", "prediction": run}
        except (ValueError, RuntimeError, AssertionError, OSError) as exc:
            session["failures"] += 1
            result["runs"][key] = {"state": "failed", "error": str(exc)}
        session.update(wall_seconds=perf_counter()-started, peak_working_set_bytes=smoke.peak_working_set())
        write_atomic(path, result)
        print(key, result["runs"][key]["state"], flush=True)
    return result

def geometry_review(box, anchor, footprint, crop, valid):
    width, height = box[2]-box[0], box[3]-box[1]
    point = center(box)
    diameter = sqrt(footprint[0]*footprint[1])
    displacement = dist(anchor, point)
    ratios = [width/footprint[0], height/footprint[1]]
    aspect = ratios[0]/ratios[1]
    coverage = area(box)/area(crop)
    raster = (floor(box[0])-crop[0], floor(box[1])-crop[1],
              ceil(box[2])-crop[0], ceil(box[3])-crop[1])
    fraction = ImageStat.Stat(valid.crop(raster)).mean[0]/255
    expected = [anchor[0]-footprint[0]/2, anchor[1]-footprint[1]/2,
                anchor[0]+footprint[0]/2, anchor[1]+footprint[1]/2]
    anchor_iou, _ = overlap(box, expected)
    flags = []
    if displacement > diameter*CONFIG["center_guard_in_diameters"]:
        flags.append("outside_guard")
    low, high = CONFIG["dimension_ratio_range"]
    if any(not low <= ratio <= high for ratio in ratios):
        flags.append("footprint_dimensions")
    if max(aspect, 1/aspect) > CONFIG["max_aspect_factor"]:
        flags.append("aspect_ratio")
    if coverage > CONFIG["max_crop_coverage"]:
        flags.append("broad_crop_box")
    if fraction < CONFIG["minimum_alpha"]:
        flags.append("invalid_alpha")
    return {"center_xy": point, "distance_to_guard_px": displacement, "dimension_ratios": ratios,
            "aspect_factor": max(aspect, 1/aspect), "crop_coverage": coverage,
            "expected_box_iou": anchor_iou, "valid_fraction": fraction, "rejections": flags}


def select(candidates, footprint):
    """Cluster overlapping spatial hypotheses. Preserve every label inside each cluster."""
    groups = []
    d = sqrt(footprint[0]*footprint[1])
    for row in sorted((c for c in candidates if not c["rejections"]),
                      key=lambda c: (c["distance_to_guard_px"], c["id"])):
        compatible = [g for g in groups if all(
            overlap(row["box_native_xyxy"], other["box_native_xyxy"])[0] >= CONFIG["duplicate_iou"]
            and dist(row["center_xy"], other["center_xy"]) <= d*CONFIG["duplicate_center_in_diameters"]
            for other in g)]
        # A bridge across competing clusters remains its own hypothesis.
        if len(compatible) == 1:
            compatible[0].append(row)
        else:
            groups.append([row])
    hypotheses = []
    for group in groups:
        scales = sorted({c["scale"] for c in group})
        by_scale = [[c["center_xy"] for c in group if c["scale"] == scale] for scale in scales]
        points = [[median(p[axis] for p in points) for axis in range(2)] for points in by_scale]
        hypotheses.append({"center_xy": [median(p[axis] for p in points) for axis in range(2)],
                           "scales": scales, "labels": sorted({c["label"] for c in group}),
                           "members": [c["id"] for c in group]})
    stable = [h for h in hypotheses if len(h["scales"]) >= CONFIG["minimum_scale_support"]]
    # A separate plausible location prevents automatic selection even if it has one scale.
    picked = stable[0]["center_xy"] if len(hypotheses) == 1 and len(stable) == 1 else None
    state = ("selected" if picked else "ambiguous" if len(hypotheses) > 1
             else "insufficient_scale_support" if hypotheses else "no_geometry_qualified_candidate")
    return {"automatic_xy": picked, "state": state, "hypotheses": hypotheses}


def compare_points(result, truth):
    automatic = result["automatic_xy"]
    alternatives = [h["center_xy"] for h in result["hypotheses"]]
    oracle = min(alternatives, key=lambda p: dist(p, truth), default=None)
    return automatic, oracle


def candidate_decision(site, candidates, crop_states):
    if site["state"] != "eligible":
        return {"automatic_xy": None, "hypotheses": [], "state": site["state"]}
    selection = select(candidates, site["footprint_wh"])
    if not crop_states or any(state != "completed" for state in crop_states.values()):
        selection.update(automatic_xy=None, state="incomplete_predictions")
    return selection


def summarize_errors(cases, method, keys=None):
    keys = list(cases) if keys is None else keys
    values = [cases[k]["errors_px"][method] for k in keys if cases[k]["errors_px"][method] is not None]
    return {"coverage": len(values), "mean_px": sum(values)/len(values) if values else None,
            "median_px": median(values) if values else None, "max_px": max(values, default=None)}


def analyze(inventory, crops, result):
    decisions = {}
    overlay_dir = OUT/"overlays"
    overlay_dir.mkdir(exist_ok=True)
    for key, site in inventory.items():
        candidates = []
        crop_states = {}
        for crop_id in site["planned_crops"]:
            entry = result["runs"].get(crop_id)
            crop_states[crop_id] = entry["state"] if entry else "missing"
            if not entry or entry["state"] != "completed":
                continue
            crop = crops[crop_id]
            bounds = crop["bounds_xyxy"]
            with Image.open(smoke.RAW.parent/crop["photo_path"]) as image:
                _, valid, _ = alpha_tile(image, bounds)
            run = entry["prediction"]
            validate(run, CONFIG["box_threshold"])
            if run["crop_native_xyxy"] != bounds or run["original_size_wh"] != crop["image_size_wh"]:
                raise ValueError("Cached coordinate metadata differs from crop manifest")
            for n, row in enumerate(run["detections"], 1):
                candidates.append(row | {"id": f"{crop_id}/{n}", "scale": crop["scale"]} |
                                  geometry_review(row["box_native_xyxy"], site["guarded_xy"], site["footprint_wh"],
                                                  bounds, valid))
        selection = candidate_decision(site, candidates, crop_states)
        decisions[key] = selection | {"candidates": candidates, "crop_states": crop_states}
        if site["state"] == "eligible":
            render_site(overlay_dir, key, site, crops, decisions[key])
    smoke.write_json(OUT/"candidate_conflicts.json", decisions)
    return decisions


def render_site(folder, key, site, crops, decision):
    crop = crops[site["planned_crops"][-1]]
    x, y, u, v = crop["bounds_xyxy"]
    with Image.open(smoke.RAW.parent/crop["photo_path"]) as image:
        tile, valid, _ = alpha_tile(image, (x,y,u,v))
        original = image.crop((x,y,u,v)).convert("RGB")
    pen = ImageDraw.Draw(tile)
    for c in decision["candidates"]:
        a,b,d,e = c["box_native_xyxy"]
        pen.rectangle((a-x,b-y,d-x,e-y), outline="#adadad" if c["rejections"] else "#ffc04b", width=2)
    for point, color in ((site["guarded_xy"], "white"), (decision["automatic_xy"], "#65f6bf")):
        if point:
            a,b = point[0]-x,point[1]-y
            pen.line((a-6,b,a+6,b), fill=color, width=2)
            pen.line((a,b-6,a,b+6), fill=color, width=2)
    pen.text((4,4), f"{key} | {decision['state']}", fill="white", stroke_width=2, stroke_fill="black")
    Image.composite(tile, original, valid).save(folder/f"{key}.png")


def evaluate(inventory, decisions):
    prior = {r["component_id"]: r["centers_xy"] for r in read(
        ROOT/"outputs/step7c/local_registration/automatic_predictions.json")["entries"]}
    combined = read(ROOT/"outputs/step7f/environment/smoke_predictions.json")["cpu"]
    pilot = read(ROOT/"outputs/step7f/pilot/pilot_predictions.json")["predictions"]
    reviewed = read(REVIEW/"reviewed_annotations.json")["entries"]
    cases = {}
    methods = ("identity", "guarded", "local", "automatic", "guarded_with_update",
               "native_oracle", "native_raw_oracle", "combined_oracle", "pilot_oracle")
    for ann in reviewed:
        key, truth = ann["component_id"], ann["observed_mounting_site_center_xy"]
        if not ann["localization_verified"] or truth is None:
            continue
        site, decision = inventory[key], decisions[key]
        auto, oracle = compare_points(decision, truth)
        guarded = site["guarded_xy"]
        points = {"identity": prior[key]["identity"], "guarded": guarded, "local": prior[key]["local"],
                  "automatic": auto, "guarded_with_update": auto if auto is not None else guarded,
                  "native_oracle": oracle,
                  "native_raw_oracle": min((c["center_xy"] for c in decision["candidates"]),
                                          key=lambda p: dist(p, truth), default=None)}
        old_regions = {}
        for mode, old in (("combined_oracle", combined), ("pilot_oracle", pilot)):
            eligible = [r for r in old if r["image"] == "data/raw/"+site["photo_path"]
                        and r["crop_native_xyxy"][0] <= truth[0] < r["crop_native_xyxy"][2]
                        and r["crop_native_xyxy"][1] <= truth[1] < r["crop_native_xyxy"][3]]
            old_regions[mode] = sorted({r["id"] for r in eligible})
            points[mode] = min((center(c["box_native_xyxy"]) for r in eligible for c in r["detections"]),
                               key=lambda p:dist(p,truth), default=None)
        cases[key] = {"verified_center_xy": truth, "centers_xy": points, "prior_regions": old_regions,
                      "errors_px": {m: dist(p,truth) if p is not None else None for m,p in points.items()},
                      "state": decision["state"], "hypotheses": len(decision["hypotheses"]),
                      "rejected": sum(bool(c["rejections"]) for c in decision["candidates"])}
    paired = [k for k,r in cases.items() if r["errors_px"]["automatic"] is not None]
    regressions = {k:r["errors_px"]["automatic"]-r["errors_px"]["guarded"] for k,r in cases.items()
                   if r["errors_px"]["automatic"] is not None and r["errors_px"]["guarded"] is not None
                   and r["errors_px"]["automatic"] > r["errors_px"]["guarded"]}
    return {"cases": cases, "metrics": {m: summarize_errors(cases,m) for m in methods},
            "paired_guarded_automatic": {"sites": paired, **{m:summarize_errors(cases,m,paired)
                                                             for m in ("guarded","automatic")}},
            "regressions_px": regressions,
            "site_states": dict(Counter(r["state"] for r in decisions.values())),
            "oracle_note": "Native oracle uses geometry-qualified hypotheses. Native raw oracle uses every saved native detection. Prior oracles use any saved box from a crop containing the verified point. These diagnostic upper bounds have different proposal pools."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Run the four preselected smoke cases only.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    inventory, crops = prepare()
    result = run_model(crops, args.pilot)
    if not args.pilot:
        decisions = analyze(inventory, crops, result)
        smoke.write_json(OUT/"localization_evaluation.json", evaluate(inventory, decisions))


if __name__ == "__main__":
    main()
