"""Step 7F.5B. Offline bounded absence experiment on cached mounting locations."""
from collections import Counter
from dataclasses import asdict
from math import dist, sqrt
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cadinspect.evidence_fusion import FusionConfig, fuse
from cadinspect.structural_matching import StructuralConfig, inspect_structure
from scripts.evaluate_grounding_dino_pilot import area, center, overlap, read
from scripts.grounding_dino_smoke import ROOT, peak_working_set, write_json
from scripts.inspect_hybrid import RAW, alpha, pixels, region_data, window

OUT = ROOT/"outputs/step7f/absence_recovery"
ASSOC = OUT.parent/"association"
CONFIG = {
    "min_box_iou": .80, "min_area_ratio": .80, "max_center_distance_diameters": .10,
    "anchor_distance_diameters": .15, "min_opening_stability": 4,
    "min_alpha": .85, "perturbation_px": 2,
    "opening_thresholds": asdict(FusionConfig()),
}
MODES = ("A_frozen", "B_duplicates", "C_recentered", "D_combined")
CLASSICAL_WARNING = "Classical CV has a competing location."


def classify_pair(match, diameter, associated, opening, neighboring_centers):
    result = {"kind": "no_warning", "candidates": [match.get("best"), match.get("runner_up")]}
    if not match.get("ambiguous"):
        return result
    best, runner = result["candidates"]
    if not best or not runner or associated is None:
        return result | {"kind": "unresolved_missing_location"}
    a, b = best["bbox"], runner["bbox"]
    iou, containment = overlap(a, b)
    ratio = min(area(a), area(b))/max(area(a), area(b))
    centers = [center(a), center(b)]
    separation = dist(*centers)
    radius = CONFIG["anchor_distance_diameters"]*diameter
    result.update(iou=iou, containment=containment, area_ratio=ratio, center_separation_px=separation,
                  centers_xy=centers, opening_xy=opening, associated_xy=associated)
    if ratio < CONFIG["min_area_ratio"] and containment >= CONFIG["min_box_iou"]:
        return result | {"kind": "nested_or_different_structure"}
    if iou < CONFIG["min_box_iou"] or ratio < CONFIG["min_area_ratio"] or separation > CONFIG["max_center_distance_diameters"]*diameter:
        return result | {"kind": "competing_or_unresolved_geometry"}
    if opening is None or any(dist(p, opening) > radius or dist(p, associated) > radius for p in centers):
        return result | {"kind": "unresolved_opening_agreement"}
    if any(dist(q, p) <= dist(associated, p) for q in neighboring_centers for p in centers):
        return result | {"kind": "competing_neighbor"}
    return result | {"kind": "duplicate_same_site"}


def qualifies(rim):
    c = CONFIG["opening_thresholds"]
    return (rim.edge_coverage >= c["min_rim_coverage"] and sum(rim.coverage_sectors) >= c["min_rim_sectors"]
            and rim.longest_run_fraction >= c["min_contiguous_fraction"]
            and rim.radial_consistency >= c["min_radial_consistency"]
            and rim.center_minus_context <= -c["min_dark_interior"]
            and rim.radial_step >= c["min_outward_step"] and rim.inner_edge_coverage <= c["max_opening_inner_edges"])


def measure(row, tile, mask, bounds, shift, point, diameter, structural, registration):
    x, y = bounds[:2]
    dx, dy = shift
    transform = np.float64([[1, 0, dx-x], [0, 1, dy-y]])
    projected = cv2.warpAffine(mask, transform, tile.shape[:2][::-1], flags=cv2.INTER_NEAREST)
    evidence = inspect_structure(row["name"], tile, projected != 0, alpha(tile),
                                 radius=registration.get("search_radius_px"), config=structural)
    u,v,w,h = cv2.boundingRect(projected)
    match = row["evidence_provenance"]["classical_match"]
    output = fuse({"structure": evidence, "registration": registration.get("registration"),
                   "classical_cv": match, "expected_bbox_xyxy_exclusive": [x+u,y+v,x+u+w,y+v+h],
                   "origin": [x,y], "component_id": row["component_id"]})
    rims = [asdict(r) | {"center_native_xy": [r.center_xy[0]+x,r.center_xy[1]+y],
                         "passes_opening_thresholds": qualifies(r)} for r in evidence.partial_rim_candidates]
    observed = output["observed_candidate_xy"]
    bounded = (output["status"] == "ABSENT" and observed is not None
               and dist(observed, point) <= CONFIG["anchor_distance_diameters"]*diameter)
    return {"center_xy": point, "image_bounds_xyxy": bounds, "native_stencil_translation_xy": shift,
            "target_alpha_fraction": evidence.alpha_valid_fraction, "stencil_area_px": evidence.expected.area_px,
            "structure_state": evidence.cue_summary, "rims": rims, "parts": [asdict(c) for c in evidence.component_candidates],
            "contour_openings": [asdict(c) for c in evidence.mounting_candidates],
            "fusion": output, "bounded_opening": bounded}


def stable_opening(trials):
    return bool(trials and trials[0]["bounded_opening"]
                and sum(t["bounded_opening"] for t in trials) >= CONFIG["min_opening_stability"]
                and not any(t["parts"] for t in trials))


def decide(row, a, occupancy, evidence, structural_stable, classical, baseline, resolve_duplicates):
    """Reuse the existing OPENING status and carry forward every prior PRESENT result."""
    if baseline in {"PRESENT", "ABSENT", "NOT_ASSESSABLE"}:
        return baseline, "Existing disposition preserved."
    if row["family"] != "bolt_or_screw" or a["state"] != "associated":
        return "UNCERTAIN", "No unique supported association for an expected bolt or screw."
    if a["shared_neighbor_anchors"]:
        return "UNCERTAIN", "The associated location has shared hardware anchors."
    if not evidence:
        return "UNCERTAIN", "No structural evidence for the associated mounting location."
    if ((row["validity"].get("target_fraction") or 0) < CONFIG["min_alpha"]
            or (evidence.get("target_alpha_fraction") or 0) < CONFIG["min_alpha"]):
        return "UNCERTAIN", "Native target support is insufficient."
    # A visible, footprint-compatible opening is needed in addition to alpha-valid pixels.
    if not evidence["bounded_opening"] or not structural_stable:
        return "UNCERTAIN", "The unchanged structural opening gates lack stable, visible site support."
    if (occupancy.get("associated") or {}).get("stable_vote") != "EMPTY":
        return "UNCERTAIN", "The associated site lacks stable EMPTY occupancy."
    if any(v and any(t["occupancy"] == "OCCUPIED" for t in v["readings"]) for v in occupancy.values()):
        return "UNCERTAIN", "Plausible center trials contain contradictory occupied evidence."
    warnings = evidence["fusion"]["contradictory_evidence"]
    unresolved = [w for w in warnings if not (w == CLASSICAL_WARNING and resolve_duplicates
                                              and classical["kind"] == "duplicate_same_site")]
    if unresolved:
        return "UNCERTAIN", "Competing-location or structural warning remains unresolved."
    return "ABSENT", "Stable empty site and footprint-compatible visible structural opening agree."


def evaluate(decisions):
    annotations = read(ROOT/"outputs/step7c/annotation/reviewed_annotations.json")["entries"]
    review = {r["component_id"]:r["status"] for r in annotations if r["status"] and r["component_id"] in decisions}
    absent = [k for k,v in review.items() if v == "ABSENT"]
    present = [k for k,v in review.items() if v == "PRESENT"]
    controls = [k for k,v in review.items() if v == "UNCERTAIN"]
    if (len(absent),len(present),len(controls)) != (2,4,2):
        raise ValueError("Reviewed cohort changed")
    metrics = {}
    for mode in MODES:
        counts = Counter(decisions[k][mode]["status"] for k in absent+present)
        metrics[mode] = {"correct_absent":sum(decisions[k][mode]["status"]=="ABSENT" for k in absent),
                         "incorrect_absent":sum(decisions[k][mode]["status"]=="ABSENT" for k in present),
                         "abstentions":counts["UNCERTAIN"]+counts["NOT_ASSESSABLE"],
                         "altered_controls":{k:decisions[k][mode]["status"] for k in controls},
                         "unreviewed":dict(Counter(v[mode]["status"] for k,v in decisions.items() if k not in review))}
    final = metrics[MODES[-1]]
    return {"reviewed": {k:{"label":v,"variants":decisions[k]} for k,v in review.items()}, "metrics":metrics,
            "accepted": final["correct_absent"]==2 and final["incorrect_absent"]==0
            and set(final["altered_controls"].values())=={"UNCERTAIN"}}

def main():
    started = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    overlays = OUT/"overlays"
    overlays.mkdir(exist_ok=True)
    write_json(OUT/"experiment_config.json", CONFIG | {
        "new_model_forwards":0, "normalization":"none", "cohort":"all 24 indexed sites",
        "visibility_proxy":"supported same-site opening and valid target pixels; physical occlusion remains unverified",
        "variant_baseline":"B retains saved structural evidence; C/D use associated-center replay",
    })
    a = read(ASSOC/"site_associations.json")
    occupancy = read(ASSOC/"occupancy_comparison.json")["cases"]
    saved = read(ASSOC/"experimental_decisions.json")
    inventory = read(OUT.parent/"native_localization/case_inventory.json")
    detector = read(OUT.parent/"native_localization/candidate_conflicts.json")
    frozen = {r["component_id"]:r for r in read(ROOT/"outputs/step7d/hybrid_corrected/inspection.json")["records"]}
    geoms = {(r["assembly"],r["stencil"]):r for r in read(
        ROOT/"outputs/step7d/dominant_stencil/region_inventory.json")["entries"]}
    assemblies = {r["id"]:r for r in read(ROOT/"configs/dataset_manifest.json")["assemblies"]}
    structural = StructuralConfig(**read(ROOT/"configs/structural_inspection.json")["structural"])
    comparisons, classical, stability, decisions = {}, {}, {}, {}
    for key, site in a.items():
        row = frozen[key]
        baseline = saved[key]["variants"]["E_fusion"]
        comparisons[key] = {"state":site["state"], "modes":{}, "visibility":row["validity"]}
        sources = comparisons[key]["modes"]
        replay, distinct, photo = {}, None, None
        if inventory[key]["state"] == "eligible":
            assembly, number = row["assembly_id"], row["stencil_value"]
            if row["localization"]["method"] != "guarded_identity":
                raise ValueError("Only guarded identity footprints were prequalified")
            geom = geoms[assembly,number]
            photo = pixels(RAW/row["photo_path"])
            raw = pixels(RAW/assemblies[assembly]["mask"])
            raw = raw if raw.ndim==2 else raw[...,0]
            labels, order = region_data(raw==number, geom)
            mask = np.isin(labels, [order[n-1][0] for n in geom["clusters"][0]["region_ids"]]).astype(np.uint8)
            diameter = sqrt(np.prod(inventory[key]["footprint_wh"]))
            cv = read(ROOT/row["evidence_provenance"]["classical"])
            saved_cv = next(x for x in cv["components"] if x["stencil_value"]==number)
            saved_fusion = row["occupancy_evidence"]["fusion"]
            anchored = site["guarded_xy"]
            distinct = [r["localization"]["center_xy"] for r in frozen.values()
                        if r["component_id"]!=key and r["photo_id"]==row["photo_id"]
                        and r["family"] in {"nut","washer","bolt_or_screw"} and r["localization"]["center_xy"]]
            for mode, point in (("guarded",anchored),("detector",detector[key]["automatic_xy"]),("associated",site["associated_xy"])):
                if point is None:
                    sources[mode] = None
                    continue
                token = tuple(point)
                if token not in replay:
                    bounds = window(point,max(40,round(diameter)),row["image_size_wh"])
                    x,y,u,v = bounds
                    tile = photo[y:v,x:u]
                    delta = CONFIG["perturbation_px"]
                    offsets = ((0,0),(-delta,0),(delta,0),(0,-delta),(0,delta))
                    replay[token] = [measure(row,tile,mask,bounds,
                                              tuple(round(point[z]+t[z]-anchored[z]) for z in range(2)),
                                              [point[z]+t[z] for z in range(2)],diameter,structural,saved_cv)
                                     for t in offsets]
                sources[mode] = {"central":replay[token][0], "stable":stable_opening(replay[token])}
            stability[key] = {"modes": {mode:{"trials":replay[tuple(source["central"]["center_xy"])],
                                               "stable":source["stable"]}
                                        for mode,source in sources.items() if source},
                              "occupancy": {k:v["counts"] if v else None for k,v in occupancy[key].items()}}
            extrap = sources.get("associated")
            new = extrap["central"] if extrap else None
            cached = {"fusion":saved_fusion,"target_alpha_fraction":row["validity"]["target_fraction"],
                      "bounded_opening": saved_fusion["status"]=="ABSENT" and site["associated_xy"] is not None
                      and saved_fusion["observed_candidate_xy"] is not None
                      and dist(saved_fusion["observed_candidate_xy"],site["associated_xy"]) <= CONFIG["anchor_distance_diameters"]*diameter}
            match = row["evidence_provenance"]["classical_match"]
            classical[key] = {"cached_opening":classify_pair(match,diameter,site["associated_xy"],
                                                           saved_fusion["observed_candidate_xy"],distinct),
                              "recentered_opening":classify_pair(match,diameter,site["associated_xy"],
                                                                new["fusion"]["observed_candidate_xy"] if new else None,distinct),
                              "provenance":row["evidence_provenance"]["classical"]}
            comparisons[key]["frozen_structural"] = cached
        else:
            cached, new, extrap = None,None,None
            classical[key] = {"cached_opening":{"kind":"blocked"},"recentered_opening":{"kind":"blocked"}}
        decisions[key] = {MODES[0]:{"status":baseline,"reason":saved[key]["reason"],"source":"Step 7F.4"}}
        for mode,val,stable,kind,resolve in (
            (MODES[1],cached,bool(cached and cached["bounded_opening"]),"cached_opening",True),
            (MODES[2],new,bool(extrap and extrap["stable"]),"recentered_opening",False),
            (MODES[3],new,bool(extrap and extrap["stable"]),"recentered_opening",True)):
            status, reason = decide(row,site,occupancy.get(key,{}),val,stable,classical[key][kind],baseline,resolve)
            decisions[key][mode] = {"status":status,"reason":reason,"source":kind,
                                    "localization_source":"Step 7F.4 associated center" if site["associated_xy"] else "unavailable"}
        if photo is not None:
            source = sources.get("associated") or sources["guarded"]
            m = source["central"]
            x,y,u,v = m["image_bounds_xyxy"]
            original = Image.fromarray(photo[y:v,x:u]).convert("RGB")
            im = original.copy()
            pen = ImageDraw.Draw(im)
            for rim in m["rims"]:
                # Show measured centers, since an axis-aligned ellipse would misrepresent tilted rims.
                p,q = rim["center_native_xy"][0]-x,rim["center_native_xy"][1]-y
                pen.ellipse((p-4,q-4,p+4,q+4),outline="#77ffc5" if rim["passes_opening_thresholds"] else "#ffc05c",width=2)
            p,q = m["center_xy"][0]-x,m["center_xy"][1]-y
            pen.line((p-5,q,p+5,q), fill="white")
            pen.line((p,q-5,p,q+5), fill="white")
            pen.text((4,4),f"{key} | {decisions[key][MODES[-1]]['status']}",
                     fill="white",stroke_width=2,stroke_fill="black")
            if photo.shape[2] == 4:
                valid = Image.fromarray(alpha(photo[y:v,x:u]).astype(np.uint8)*255)
                im = Image.composite(im, original, valid)
            im.save(overlays/f"{key}.png")
    for name, data in (("classical_association",classical),("opening_evidence_comparison",comparisons),
                       ("stability_analysis",stability),("experimental_decisions",decisions)):
        write_json(OUT/f"{name}.json",data)
    evaluation = evaluate(decisions)
    evaluation.update(runtime_seconds=perf_counter()-started, peak_working_set_bytes=peak_working_set(),
                      structural_replays=sum(len({tuple(t["center_xy"]) for mode in s["modes"].values()
                                                  for t in mode["trials"]}) for s in stability.values()))
    write_json(OUT/"decision_evaluation.json",evaluation)


if __name__ == "__main__":
    main()
