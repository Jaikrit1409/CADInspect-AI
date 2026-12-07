"""Offline association and conservative inspection using cached Step 7F.3 boxes."""
from collections import Counter
from itertools import combinations
from math import dist, isfinite, sqrt
from statistics import mean, median
import subprocess
import sys
from time import perf_counter

from PIL import Image, ImageDraw

from scripts.evaluate_grounding_dino_pilot import overlap, read
from scripts.grounding_dino_smoke import ROOT, peak_working_set, write_json
from scripts.grounding_dino_native import OUT as NATIVE, FROZEN, REVIEW

OUT = ROOT / "outputs/step7f/association"
CONFIG = {"same_center_diameters": .12, "minimum_iou": .50, "minimum_containment": .85,
          "nested_area_ratio": .80, "minimum_alpha": .85, "maximum_crop_fraction": .80,
          "neighbor_shared_diameters": .20, "neighbor_advantage_diameters": .10,
          "near_equal_neighbor_centers_diameters": .25, "minimum_scales": 2,
          "perturbation_px": 2, "minimum_stable_votes": 4, "structural_position_guard_diameters": .15}
VARIANTS = ("A_guarded", "B_native_fallback", "C_association", "D_occupancy", "E_fusion")
HARDWARE = {"nut", "washer", "bolt_or_screw"}
DEFINITIVE = {"PRESENT", "ABSENT"}


def same_site(first, second, diameter):
    iou, contains = overlap(first["box_native_xyxy"], second["box_native_xyxy"])
    close = dist(first["center_xy"], second["center_xy"]) <= CONFIG["same_center_diameters"]*diameter
    return close and (iou >= CONFIG["minimum_iou"] or contains >= CONFIG["minimum_containment"])


def coherent_groups(candidates, diameter):
    groups = [[row] for row in sorted(candidates, key=lambda row: row["id"])]
    while True:
        compatible = [(max(dist(a["center_xy"], b["center_xy"]) for a in first for b in second), i, j)
                      for (i, first), (j, second) in combinations(enumerate(groups), 2)
                      if all(same_site(a, b, diameter) for a in first for b in second)]
        if not compatible:
            return groups
        _, i, j = min(compatible)
        groups[i].extend(groups.pop(j))


def associate(site, old, neighbors):
    point = site["guarded_xy"]
    footprint = site["footprint_wh"]
    base = {"guarded_xy": point, "B_xy": old["automatic_xy"] or point, "C_xy": point,
            "associated_xy": None, "state": site["state"], "groups": [], "candidates": []}
    if site["state"] != "eligible":
        return base
    diameter = sqrt(footprint[0]*footprint[1])
    records = []
    for candidate in old["candidates"]:
        exclusions = list(candidate["rejections"])
        box = candidate["box_native_xyxy"]
        if not all(map(isfinite, box)) or box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError(f"Invalid cached native box {candidate['id']}")
        if candidate["valid_fraction"] < CONFIG["minimum_alpha"]:
            exclusions.append("alpha_invalid")
        if candidate["crop_coverage"] > CONFIG["maximum_crop_fraction"]:
            exclusions.append("whole_crop")
        p = candidate["center_xy"]
        target_distance = dist(p, point)
        competing = [
            key for key, other in neighbors
            if dist(other, point) > CONFIG["neighbor_shared_diameters"]*diameter
            and dist(p, other) <= CONFIG["near_equal_neighbor_centers_diameters"]*diameter
            and dist(p, other)+CONFIG["neighbor_advantage_diameters"]*diameter < target_distance
        ]
        if competing:
            exclusions.append("closer_distinct_guarded_hardware")
        records.append(candidate | {"association_exclusions": exclusions, "competing_neighbors": competing})
    qualified = [r for r in records if not r["association_exclusions"]]
    groups = []
    for group in coherent_groups(qualified, diameter):
        scales = sorted({r["scale"] for r in group})
        scale_centers = [[median(r["center_xy"][axis] for r in group if r["scale"] == scale)
                          for axis in range(2)] for scale in scales]
        relations = []
        for a, b in combinations(group, 2):
            iou, coverage = overlap(a["box_native_xyxy"], b["box_native_xyxy"])
            if iou <= CONFIG["nested_area_ratio"]*coverage and coverage >= CONFIG["minimum_containment"]:
                relations.append({"members": [a["id"], b["id"]], "iou": iou, "containment": coverage,
                                  "physical_identity": "unresolved"})
        groups.append({"center_xy": [median(p[axis] for p in scale_centers) for axis in range(2)],
                       "scales": scales, "labels": sorted({r["label"] for r in group}),
                       "members": [r["id"] for r in group], "nested_pairs": relations})
    state = "no_qualified_candidate" if not groups else "ambiguous" if len(groups) > 1 else "single_scale"
    associated = None
    if any(v != "completed" for v in old["crop_states"].values()) or not old["crop_states"]:
        state = "incomplete"
    elif len(groups) == 1 and len(groups[0]["scales"]) >= CONFIG["minimum_scales"]:
        state, associated = "associated", groups[0]["center_xy"]
    return base | {"state": state, "groups": groups, "candidates": records, "associated_xy": associated,
                   "C_xy": associated or point, "neighbors_considered": len(neighbors),
                   "shared_neighbor_anchors": [key for key,p in neighbors
                                               if dist(point,p) <= CONFIG["neighbor_shared_diameters"]*diameter]}


def occupancy_consensus(readings):
    base = readings[0]["occupancy"]
    counts = Counter(x["occupancy"] for x in readings)
    stable = (base in {"EMPTY", "OCCUPIED"} and counts[base] >= CONFIG["minimum_stable_votes"]
              and len(counts.keys() - {base, "UNCERTAIN"}) == 0)
    return {"center_vote": base, "stable_vote": base if stable else "UNCERTAIN", "counts": dict(counts),
            "readings": readings}


def probe_worker():
    """Run existing native OpenCV probe using the unchanged CV dependency environment."""
    import numpy as np
    from scripts.inspect_hybrid import probe_site

    jobs = read(OUT/"occupancy_jobs.json")
    results = {}
    started = perf_counter()
    for key, job in jobs.items():
        with Image.open(ROOT/"data/raw"/job["photo_path"]) as image:
            photo = np.asarray(image)
        by_center = {}
        modes = {}
        for mode, point in job["centers"].items():
            if point is None:
                modes[mode] = None
                continue
            coordinate = tuple(point)
            if coordinate not in by_center:
                delta = CONFIG["perturbation_px"]
                offsets = ((0,0), (-delta,0), (delta,0), (0,-delta), (0,delta))
                records = [probe_site(photo, (point[0]+x, point[1]+y), job["diameter"]) | {"offset_xy":[x,y]}
                           for x,y in offsets]
                by_center[coordinate] = occupancy_consensus(records)
            modes[mode] = by_center[coordinate]
        results[key] = modes
    write_json(OUT/"occupancy_comparison.json", {"cases": results, "wall_seconds": perf_counter()-started,
                                                "peak_working_set_bytes": peak_working_set(),
                                                "probe": "scripts.inspect_hybrid.probe_site; unchanged SiteConfig"})


def compatibility(row, association):
    o = row["occupancy_evidence"] or {}
    fusion = o.get("fusion", {})
    names = {"nut": "polygonal_nut_candidate", "washer": "concentric_washer_candidate",
             "bolt_or_screw": "bolt_head_candidate"}
    required = {"nut": {"central_bore_candidate"}, "washer": {"concentric_centers"},
                "bolt_or_screw": {"internal_drive_candidate", "external_polygonal_drive_candidate"}}
    family = row["family"]
    candidates = (row["identity_evidence"] or {}).get("candidates", [])
    supportive = [r for r in candidates if r["kind"] == names.get(family)
                  and set(r["cues"]) & required.get(family, set())]
    labels = sorted({label for group in association["groups"] for label in group["labels"]})
    return {"expected_family": family, "structural_candidates": candidates, "family_compatible": bool(supportive),
            "exact_identity_supported": bool((row["identity_evidence"] or {}).get("expected_component_supported")),
            "detector_labels": labels, "structural_fusion": fusion,
            "limitation": "Shared site and structural family cues do not establish a distinct exact component."}


def decide(row, association, probes, hardware):
    if row["final_status"] == "NOT_ASSESSABLE":
        return "NOT_ASSESSABLE", "Frozen assessability definition applies."
    if association["state"] != "associated":
        return "UNCERTAIN", "No unique scale-supported detector association."
    if association["shared_neighbor_anchors"]:
        return "UNCERTAIN", "Nearby guarded hardware identities share the location."
    if (row["validity"].get("target_fraction") or 0) < CONFIG["minimum_alpha"]:
        return "UNCERTAIN", "Native target validity is inadequate."
    probe = probes.get("associated")
    if probe is None or probe["stable_vote"] == "UNCERTAIN":
        return "UNCERTAIN", "Associated occupancy is unavailable or unstable under center changes."
    vote = probe["stable_vote"]
    if any(p is not None and p["center_vote"] in {"EMPTY", "OCCUPIED"} and p["center_vote"] != vote
           for p in probes.values()):
        return "UNCERTAIN", "Definitive occupancy conflicts across center choices."
    if vote == "OCCUPIED" and not (hardware["family_compatible"] and hardware["exact_identity_supported"]):
        return "UNCERTAIN", "Occupied site lacks distinct exact component identity support."
    fusion = hardware["structural_fusion"]
    target = "ABSENT" if vote == "EMPTY" else "PRESENT"
    observed = fusion.get("observed_candidate_xy")
    diameter = probe["readings"][0]["nominal_diameter_px"]
    if (fusion.get("status") != target or fusion.get("contradictory_evidence") or observed is None
            or dist(observed, association["associated_xy"]) > CONFIG["structural_position_guard_diameters"]*diameter):
        return "UNCERTAIN", "Structural evidence does not corroborate the required site and component decision."
    return target, fusion["rationale"]

def oracle_center(association, truth):
    return min((g["center_xy"] for g in association["groups"]), key=lambda p: dist(p, truth), default=None)


def error_stats(values):
    return {"coverage": len(values), "mean_px": mean(values) if values else None,
            "median_px": median(values) if values else None, "max_px": max(values, default=None)}


def evaluate(associations, occupancy, decisions):
    reviewed = {r["component_id"]: r for r in read(REVIEW/"reviewed_annotations.json")["entries"] if r["status"]}
    cases = {}
    for key, ann in reviewed.items():
        if key not in decisions:
            continue
        site = associations[key]
        point = ann["observed_mounting_site_center_xy"] if ann["localization_verified"] else None
        centers = {"A": site["guarded_xy"], "B": site["B_xy"], "C": site["C_xy"],
                   "oracle": oracle_center(site, point) if point else None}
        prior = occupancy.get(key, {})
        cases[key] = {"reviewed": ann["status"], "association": site["state"],
                      "centers_xy": centers, "errors_px": {k: dist(point, p) if point and p else None
                                                           for k,p in centers.items()},
                      "occupancy": {k: {m: v[m] for m in ("center_vote","stable_vote")}
                                    if v is not None else None for k,v in prior.items()},
                      "decisions": decisions[key]["variants"]}
    definitive = [r for r in cases.values() if r["reviewed"] in DEFINITIVE]
    controls = {k:r for k,r in cases.items() if r["reviewed"] == "UNCERTAIN"}
    if len(definitive) != 6 or len(controls) != 2:
        raise ValueError("Unexpected reviewed cohort")
    metrics = {}
    for mode in VARIANTS:
        correct = sum(r["decisions"][mode] == r["reviewed"] for r in definitive)
        wrong = sum(r["decisions"][mode] in DEFINITIVE and r["decisions"][mode] != r["reviewed"] for r in definitive)
        metrics[mode] = {"correct": correct, "incorrect": wrong, "abstentions": 6-correct-wrong,
                         "definitive_coverage": (correct+wrong)/6,
                         "controls": {k:r["decisions"][mode] for k,r in controls.items()}}
    f = metrics[VARIANTS[-1]]
    occupancy_metrics = {}
    for source in ("guarded", "detector", "associated", "associated_fallback"):
        for field in ("center_vote", "stable_vote"):
            observed = [(r["reviewed"], (r["occupancy"].get(source) or {}).get(field)) for r in definitive]
            correct = sum(v == ("EMPTY" if expected == "ABSENT" else "OCCUPIED") for expected,v in observed)
            decided = sum(v in {"EMPTY","OCCUPIED"} for _,v in observed)
            occupancy_metrics[f"{source}_{field}"] = {"correct": correct, "incorrect": decided-correct,
                                                       "abstentions": len(observed)-decided}
    return {"reviewed_cases": cases, "variant_metrics": metrics, "occupancy_proxy_metrics": occupancy_metrics,
            "localization": {m: error_stats([r["errors_px"][m] for r in cases.values() if r["errors_px"][m] is not None])
                             for m in ("A","B","C","oracle")},
            "accepted": f["correct"] >= 4 and f["incorrect"] == 0 and set(f["controls"].values()) == {"UNCERTAIN"},
            "unreviewed": {k:v for k,v in decisions.items() if k not in cases},
            "oracle_note": "Closest associated group on verified sites, evaluation only.",
            "status_counts": dict(Counter(r["variants"][VARIANTS[-1]] for r in decisions.values()))}


def render(inventory, associations, crops):
    folder = OUT/"overlays"
    folder.mkdir(exist_ok=True)
    for key, a in associations.items():
        if not inventory[key]["planned_crops"]:
            continue
        crop = crops[inventory[key]["planned_crops"][-1]]
        x, y, u, v = crop["bounds_xyxy"]
        with Image.open(ROOT/"data/raw"/crop["photo_path"]) as im:
            original = im.crop((x,y,u,v)).convert("RGBA")
        rgb = original.convert("RGB")
        canvas = rgb.copy()
        pen = ImageDraw.Draw(canvas)
        for c in a["candidates"]:
            if not c["association_exclusions"]:
                b = c["box_native_xyxy"]
                pen.rectangle((b[0]-x,b[1]-y,b[2]-x,b[3]-y), outline="#ffd068", width=2)
        for p,color in ((a["guarded_xy"],"white"),(a["associated_xy"],"#62f9b6")):
            if p is not None:
                s,t = p[0]-x,p[1]-y
                pen.line((s-5,t,s+5,t), fill=color, width=2)
                pen.line((s,t-5,s,t+5), fill=color, width=2)
        pen.text((4,4), f"{key} | {a['state']}", fill="white", stroke_width=2, stroke_fill="black")
        valid = original.getchannel("A").point(lambda value: 255 if value == 255 else 0)
        Image.composite(canvas,rgb,valid).save(folder/f"{key}.png")


def main():
    started = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT/"experiment_config.json", CONFIG | {"dino_new_forwards": 0})
    inventory = read(NATIVE/"case_inventory.json")
    conflicts = read(NATIVE/"candidate_conflicts.json")
    crops = read(NATIVE/"crop_manifest.json")
    raw = read(NATIVE/"native_predictions.json")["runs"]
    frozen = read(FROZEN)["records"]
    if set(inventory) != set(conflicts) or set(raw) != set(crops) or len(raw) != 51:
        raise ValueError("Cached native localization artifacts do not reconcile")
    rows = {r["component_id"]:r for r in frozen if r["component_id"] in inventory}
    associations = {}
    for key, site in inventory.items():
        neighbors = [(r["component_id"], r["localization"]["center_xy"]) for r in frozen
                     if r["component_id"] != key and r["photo_id"] == site["photo_id"] and r["family"] in HARDWARE
                     and r["localization"]["center_xy"] is not None and not r["localization"]["ambiguous"]]
        cached = conflicts[key]
        for c in cached["candidates"]:
            crop_id, number = c["id"].rsplit("/",1)
            if crops[crop_id]["component_id"] != key:
                raise ValueError("Cached candidate belongs to another site")
            source = raw[crop_id]["prediction"]["detections"][int(number)-1]
            if any(c[k] != v for k,v in source.items()):
                raise ValueError("Candidate differs from its raw box or label")
        associations[key] = associate(site, cached, neighbors)
    if sum(len(a["candidates"]) for a in associations.values()) != 166:
        raise ValueError("Cached candidate population changed")
    write_json(OUT/"site_associations.json", associations)
    write_json(OUT/"nested_candidate_analysis.json", {
        key: {"step7f3_state": conflicts[key]["state"], "step7f3_hypotheses": conflicts[key]["hypotheses"],
              "state": a["state"], "groups": a["groups"]}
        for key,a in associations.items() if inventory[key]["state"] == "eligible"})
    jobs = {k: {"photo_path": inventory[k]["photo_path"],
                "diameter": sqrt(inventory[k]["footprint_wh"][0]*inventory[k]["footprint_wh"][1]),
                "centers": {"guarded": a["guarded_xy"], "detector": conflicts[k]["automatic_xy"],
                            "associated": a["associated_xy"], "associated_fallback": a["C_xy"]}}
            for k,a in associations.items() if inventory[k]["state"] == "eligible"}
    write_json(OUT/"occupancy_jobs.json", jobs)
    worker = ROOT/".venv/Scripts/python.exe"
    subprocess.run([str(worker), "-m", "scripts.grounding_dino_association", "--probe-worker"], check=True)
    occupancy = read(OUT/"occupancy_comparison.json")["cases"]
    hardware = {k: compatibility(rows[k], a) for k,a in associations.items()}
    write_json(OUT/"hardware_compatibility.json", hardware)
    decisions = {}
    for k,a in associations.items():
        row = rows[k]
        decision, reason = decide(row, a, occupancy.get(k, {}), hardware[k])
        decisions[k] = {"variants": dict.fromkeys(VARIANTS[:-1], row["final_status"]) | {VARIANTS[-1]: decision},
                        "reason": reason, "source_frozen_status": row["final_status"],
                        "association": a["state"], "structural_provenance": row["evidence_provenance"]["classical"]}
    write_json(OUT/"experimental_decisions.json", decisions)
    render(inventory, associations, crops)
    evaluation = evaluate(associations, occupancy, decisions)
    evaluation.update(association_states=dict(Counter(a["state"] for a in associations.values())),
                      wall_seconds=perf_counter()-started, parent_peak_working_set_bytes=peak_working_set(),
                      variant_note="A–D retain the frozen component decision. B/C update localization only; D exposes occupancy without identity. E is the only new component decision policy.")
    write_json(OUT/"decision_evaluation.json", evaluation)


if __name__ == "__main__":
    if sys.argv[1:] == ["--probe-worker"]:
        probe_worker()
    elif sys.argv[1:]:
        raise SystemExit("Unexpected arguments")
    else:
        main()
