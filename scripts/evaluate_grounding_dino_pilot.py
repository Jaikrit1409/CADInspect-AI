"""Evaluate saved Grounding DINO artifacts without importing or running the model."""
from collections import Counter
from itertools import combinations
from math import dist, isclose, isfinite
import json
from statistics import median

from PIL import Image

from scripts.grounding_dino_smoke import ROOT, REVISION, native_box, write_json

OUT = ROOT / "outputs/step7f/pilot"
ENV = OUT.parent / "environment"
FAMILIES = {"nut", "bolt", "washer", "opening", "cover", "enclosure", "screw"}


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read prediction artifact {path}: {exc}") from exc


def area(box):
    return (box[2]-box[0]) * (box[3]-box[1])


def overlap(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return intersection/(area(a)+area(b)-intersection), intersection/min(area(a), area(b))


def center(box):
    return [(box[0]+box[2])/2, (box[1]+box[3])/2]


def validate(run, threshold):
    try:
        crop, size = run["crop_native_xyxy"], run["original_size_wh"]
        x, y, u, v = crop
        if (any(type(n) is not int for n in (*crop, *size)) or len(size) != 2
                or not (0 <= x < u <= size[0] and 0 <= y < v <= size[1])
                or run["input_crop_size_wh"] != [u-x, v-y]):
            raise ValueError("Invalid crop metadata")
        scores = run["raw_query_max_scores"]
        if not scores or not all(isfinite(s) and 0 <= s <= 1 for s in scores):
            raise ValueError("Invalid raw query scores")
        expected = [s for s in scores if s > threshold]
        if expected != [d["score"] for d in run["detections"]]:
            raise ValueError("Detections do not reconcile with retained queries")
        for detection in run["detections"]:
            converted = native_box(detection["box_crop_xyxy"], crop, size)
            saved = detection["box_native_xyxy"]
            if (len(saved) != 4 or not all(isclose(a,b,abs_tol=1e-5) for a,b in zip(saved,converted))
                    or not isinstance(detection["label"], str)):
                raise ValueError("Invalid native box or label")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Malformed run: {exc}") from exc


def aggregate(runs):
    regions = {}
    candidates = []
    for run in runs:
        region = run["id"]
        category = run.get("category", "combined")
        counts = regions.setdefault(region, {})
        if category in counts:
            raise ValueError(f"Duplicate run {region}/{category}")
        detections = run["detections"]
        counts[category] = len(detections)
        for number, row in enumerate(detections, 1):
            box = row["box_native_xyxy"]
            candidates.append(row | {
                "id": f"{region}/{category}/{number}", "region": region, "category": category,
                "center_native_xy": center(box), "area_px2": area(box),
                "width_px": box[2]-box[0], "height_px": box[3]-box[1],
                "crop_coverage": area(box)/area(run["crop_native_xyxy"]),
                "evidence": "unadjudicated_localization_candidate",
            })
    return regions, candidates


def conflicts(candidates):
    pairs = []
    for a, b in combinations(candidates, 2):
        if a["region"] != b["region"] or a["category"] == b["category"]:
            continue
        iou, containment = overlap(a["box_native_xyxy"], b["box_native_xyxy"])
        if iou >= .30 or containment >= .80:
            pairs.append({"region": a["region"], "candidates": [a["id"], b["id"]],
                          "classes": [a["category"], b["category"]], "iou": iou,
                          "intersection_over_smaller": containment,
                          "evidence": "overlap_requires_review"})
    return pairs


def size_stats(candidates):
    return {field: {"min": min(values), "median": median(values), "max": max(values)}
            for field in ("width_px", "height_px", "area_px2", "crop_coverage")
            if (values := [c[field] for c in candidates])}


def main():
    pilot = read(OUT/"pilot_predictions.json")
    smoke = read(ENV/"smoke_predictions.json")
    runs, combined = pilot["predictions"], smoke["cpu"]
    if pilot["revision"] != REVISION or smoke["revision"] != REVISION or not pilot["offline"]:
        raise ValueError("Unexpected checkpoint or execution mode")
    if read(OUT/"partial_predictions.json") != runs:
        raise ValueError("Partial and completed saved predictions differ")
    baseline = {r["id"]: r for r in combined}
    for run, class_specific in [(r, False) for r in combined] + [(r, True) for r in runs]:
        validate(run, smoke["box_threshold"])
        ref = baseline[run["id"]]
        for key in ("crop_native_xyxy", "image", "original_size_wh"):
            if run[key] != ref[key]:
                raise ValueError(f"Region metadata mismatch: {run['id']} {key}")
        if run["device"] != "cpu":
            raise ValueError("Unexpected device")
        if class_specific and any(run[key] != smoke[key] for key in ("box_threshold", "text_threshold")):
            raise ValueError("Pilot threshold mismatch")
        overlay = (OUT / run["overlay"]) if "category" in run else ROOT / run["overlay"]
        with Image.open(overlay) as im:
            if list(im.size) != run["input_crop_size_wh"]:
                raise ValueError(f"Overlay size mismatch: {overlay}")
    for ref in baseline.values():
        with Image.open(ROOT/ref["image"]) as im:
            if list(im.size) != ref["original_size_wh"]:
                raise ValueError("Original dimensions differ")
    regions, candidates = aggregate(runs)
    combined_regions, combined_candidates = aggregate(combined)
    if (set(regions) != set(combined_regions) or any(set(v) != FAMILIES for v in regions.values())
            or pilot["runs"] != len(runs) or pilot["detections"] != len(candidates)
            or not isclose(pilot["inference_seconds"], sum(r["inference_seconds"] for r in runs))):
        raise ValueError("Incomplete or inconsistent pilot")
    prompts = {r["category"]: r["prompt"] for r in runs}
    if any(r["prompt"] != prompts[r["category"]] for r in runs):
        raise ValueError("Inconsistent class prompt")
    annotated = read(ROOT/"outputs/step7c/annotation/reviewed_annotations.json")["entries"]
    proximity = []
    for c in candidates:
        ref = baseline[c["region"]]
        photo_id = "TestCase2" if "/TestCase2/" in ref["image"] else "AI_sample_CAD"
        x,y,u,v = ref["crop_native_xyxy"]
        for row in annotated:
            point = row.get("observed_mounting_site_center_xy")
            if row.get("localization_verified") and point and row["component_id"].rsplit("--",1)[0] == photo_id:
                if x <= point[0] < u and y <= point[1] < v:
                    proximity.append({"candidate": c["id"], "reviewed_site": row["component_id"],
                                      "distance_px": dist(c["center_native_xy"],point)})
    pairs = conflicts(candidates)
    broad = [c for c in candidates + combined_candidates if c["crop_coverage"] >= .75]
    cover_boxes = [c for c in candidates if c["region"] == "cover" and c["category"] == "cover"]
    plate = [{"candidate": c["id"], "cover_candidate": p["id"], "iou": iou}
             for c in candidates if c["region"] == "cover" and c["category"] == "opening"
             for p in cover_boxes if (iou := overlap(c["box_native_xyxy"], p["box_native_xyxy"])[0]) >= .50]
    write_json(OUT/"detection_conflicts.json", {
        "criteria": {"iou": .30, "intersection_over_smaller": .80, "crop_coverage": .75, "cover_reference_iou": .50},
        "cross_class_pairs": pairs, "whole_crop_review_candidates": broad,
        "opening_cover_overlap_review_candidates": plate,
        "interpretation": "Heuristic flags. Nested fastener and washer boxes can be physically plausible.",
    })
    write_json(OUT/"pilot_evaluation.json", {
        "revision": REVISION, "source_paths": {
            "combined": (ENV/"smoke_predictions.json").relative_to(ROOT).as_posix(),
            "pilot": (OUT/"pilot_predictions.json").relative_to(ROOT).as_posix(),
            "partial": (OUT/"partial_predictions.json").relative_to(ROOT).as_posix()},
        "box_threshold": smoke["box_threshold"], "text_threshold": smoke["text_threshold"],
        "combined_prompt": smoke["prompt"], "class_prompts": prompts,
        "per_region": {k: {"class_counts": v, "class_specific": sum(v.values()),
                            "combined": combined_regions[k]["combined"]} for k,v in regions.items()},
        "per_class": {k: sum(v[k] for v in regions.values()) for k in sorted(FAMILIES)},
        "combined_decoded_labels": dict(Counter(c["label"] for c in combined_candidates)),
        "candidate_totals": {"class_specific": len(candidates), "combined": len(combined_candidates)},
        "candidate_sizes": {"class_specific": size_stats(candidates), "combined": size_stats(combined_candidates),
                            "by_region": {k: size_stats([c for c in candidates if c["region"] == k]) for k in regions}},
        "pilot_run": {k:v for k,v in pilot.items() if k != "predictions"},
        "validated_overlays": len(combined)+len(runs), "validated_native_boxes": len(candidates)+len(combined_candidates),
        "offline_repeat_match": smoke["offline_repeat"]["same_detections"],
        "cross_class_pair_count": len(pairs), "whole_crop_count": len(broad), "opening_cover_overlap_count": len(plate),
        "verified_site_distances": proximity, "class_specific_candidates": candidates,
        "combined_candidates": combined_candidates,
        "limitations": ["Scores are uncalibrated and differ across prompts.",
                        "Nut wording changed, so prompt separation was not the only variable.",
                        "Center proximity measures geometry only. Occupancy and exact identity require independent evidence."],
    })


if __name__ == "__main__":
    main()
