"""Write a blind all-photo inspection contract and separately evaluate reviewed cases."""
import argparse
from collections import Counter
from dataclasses import asdict
from math import dist, sqrt
from pathlib import Path
from statistics import mean, median
import sys
from time import perf_counter

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.evidence_fusion import fuse
from cadinspect.hybrid_inspection import candidate_center, hardware_status, summarize
from cadinspect.site_structure import describe_site
from cadinspect.stencil_centers import HARDWARE
from cadinspect.structural_matching import StructuralConfig, inspect_structure
from scripts.evaluate_localization import validate
from scripts.investigate_stencil_centers import OUT as GEOMETRY, project, registration, region_data
from scripts.prepare_localization_review import CENTER, DEST, OUTPUTS, RAW, ROOT, read, write
from scripts.register_local_sites import alpha, native_crop, pixels, window
from scripts.run_dinov2_pilot import peak_working_set

BASELINE = OUTPUTS/"step7d/hybrid"
OUT = OUTPUTS/"step7d/hybrid_corrected"
STATUSES = {"PRESENT", "ABSENT", "UNCERTAIN", "NOT_ASSESSABLE"}


def candidate_centers(record, matrix, size, saved):
    plausible = record.get("candidates", [])
    identity = [p for r in plausible if (p := project(r["center"], np.eye(3), size)) is not None]
    global_points = [p for r in plausible if (p := project(r["center"], matrix, size)) is not None]
    local = saved.get("centers",{}).get("local",{}).get("F")
    center = record.get("strategies",{}).get("F")
    return {"identity": identity, "global": global_points, "local": local,
            "guarded_identity": project(center, np.eye(3), size),
            "guarded_global": project(center, matrix, size)}


def probe_site(photo, center, diameter):
    bounds = window(center, max(40, round(diameter)), photo.shape[:2][::-1])
    x, y, u, v = bounds
    image = photo[y:v, x:u]
    return describe_site(image, alpha(image), np.asarray(center)-[x, y], diameter) | {
        "crop_bounds": bounds, "center_native_xy": list(center),
    }


def inspect_hardware(geometry, cv, cad, photo, full_mask, matrix, saved, localization, identifier, config):
    size = photo.shape[:2][::-1]
    same_grid = cad.shape[:2] == photo.shape[:2]
    alternatives = candidate_centers(geometry, matrix, size, saved)
    if not same_grid:
        alternatives.update(identity=[], guarded_identity=None)
    localization["alternatives"] = alternatives
    # Existing classical registration's held-out selection provides an independent initialization policy.
    alignment = cv.get("registration") or {}
    use_identity = same_grid and alignment.get("method") == "identity"
    key = "guarded_identity" if use_identity else "guarded_global"
    center = alternatives[key]
    localization.update(center_xy=center, method=key if center is not None else None,
                        quality="guarded approximation" if center is not None else "unavailable")
    if center is None:
        return "UNCERTAIN", "No unique guarded hardware location.", None, None, None
    labels, ordered = region_data(full_mask, geometry)
    cluster = geometry["clusters"][0]
    region_labels = [ordered[i-1][0] for i in cluster["region_ids"]]
    mask = np.isin(labels, region_labels)
    x,y,u,v = cluster["box"]
    diameter = sqrt((u-x)*(v-y))
    bounds = window(center, max(40, round(diameter)), size)
    transform = np.eye(3) if use_identity else matrix
    _, image, stencil, _, validity = native_crop(photo, cad, mask, transform, bounds)
    site = probe_site(photo, center, diameter)
    structure = inspect_structure(geometry["name"], image, stencil, validity,
                                  radius=cv.get("search_radius_px"), config=config)
    expected = cv2.boundingRect(stencil.astype(np.uint8))
    a,b,w,h = expected
    ox,oy = bounds[:2]
    expected = [a+ox,b+oy,a+ox+w,b+oy+h]
    decision = fuse({"structure":structure,"registration":alignment,"classical_cv":cv.get("match"),
                     "expected_bbox_xyxy_exclusive":expected,"origin":bounds[:2],"component_id":identifier})
    observed = candidate_center(decision, localization, diameter)
    candidate_site = probe_site(photo, observed, diameter) if observed is not None else None
    status, reason = hardware_status(decision, site, localization, diameter, candidate_site)
    localization["corroborated_candidate_xy"] = observed
    identity = {"candidates":[{"kind":r.kind,"cues":r.cues} for r in structure.component_candidates],
                "expected_component_supported":status == "PRESENT"}
    effective = candidate_site if candidate_site is not None else site
    return status, reason, effective | {"initial_probe":site, "candidate_probe":candidate_site,
                                        "fusion":decision, "structural_search":asdict(structure)}, identity, structure.alpha_valid_fraction


def predict(reference=False):
    started = perf_counter()
    OUT.mkdir(parents=True,exist_ok=True)
    geometry = read(GEOMETRY/"region_inventory.json")["entries"]
    saved = {r["component_id"]:r for r in read(GEOMETRY/"automatic_predictions.json")["entries"]}
    manifest = read(ROOT/"configs/dataset_manifest.json")
    optional = OUTPUTS/"step7d/hardware_matching/reference_selection.json"
    references = read(optional) if reference and optional.is_file() else {}
    records = []
    config = StructuralConfig(**read(ROOT/"configs/structural_inspection.json")["structural"])
    for assembly in manifest["assemblies"]:
        aid = assembly["id"]
        cad = pixels(RAW/assembly["cad"])
        labels = pixels(RAW/assembly["mask"])
        labels = labels[:,:,0] if labels.ndim == 3 else labels
        photos = [(aid,assembly["real"])] + [(aid+"__"+v["id"],v["photo"]) for v in manifest["photo_variants"] if v["assembly_id"] == aid]
        for photo_id, path in photos:
            photo = pixels(RAW/path)
            folder = OUTPUTS/"inspection_cv"/photo_id
            source = {r["stencil_value"]:r for r in read(folder/"component_evidence.json")["components"]}
            projected = {r["reference_stencil"]:r for r in read(OUTPUTS/"registration"/photo_id/"projected_components.json")["components"]}
            for geo in (r for r in geometry if r["assembly"] == aid):
                number = geo["stencil"]
                cid = f"{photo_id}--{number:03d}"
                cv, proj = source[number], projected[number]
                location = {"center_xy":None,"method":None,"ambiguous":geo.get("ambiguous",False),
                            "alternatives":None,"quality":"unavailable"}
                occupied = identity = validity = None
                if not geo["area_px"]:
                    status, reason = "NOT_ASSESSABLE","No visible CAD stencil pixels."
                elif geo["family"] in HARDWARE:
                    matrix, _ = registration(photo_id, number)
                    status, reason, occupied, identity, validity = inspect_hardware(
                        geo,cv,cad,photo,labels == number,matrix,saved.get(cid,{}),location,cid,config)
                else:
                    status = cv["decision"]["status"]
                    reason = " ".join(cv["decision"]["reasons"])
                    validity = cv.get("valid_fraction")
                    identity = {"classical_decision":cv["decision"],"evidence_kind":"structural outline and local appearance"}
                ref = references.get(cid)
                method = {"guarded_identity": "identity", "guarded_global": "global"}.get(location["method"])
                selected_ref = (ref or {}).get(method)
                supported_ref = selected_ref and selected_ref.get("occupancy") == "OCCUPIED"
                records.append({"component_id":cid,"name":geo["name"],"assembly_id":aid,"photo_id":photo_id,
                    "photo_path":path,"image_size_wh":list(photo.shape[:2][::-1]),"stencil_value":number,"family":geo["family"],
                    "cad_geometry":{"bbox":geo["combined_bbox"],"centroid":geo["combined_centroid"],"area_px":geo["area_px"],
                                    "regions":geo["regions"],"mask_path":assembly["mask"]},
                    "projected_geometry":proj,"localization":location,"occupancy_evidence":occupied,
                    "identity_evidence":identity,"final_status":status,"decision_rationale":reason,
                    "validity":{"target_fraction":validity,"projected_invalid_alpha_px":proj.get("invalid_alpha_px"),
                                "occlusion":None,"limitation":"Physical occlusion is unverified."},
                    "evidence_provenance":{"classical":f"outputs/inspection_cv/{photo_id}/component_evidence.json",
                                           "projection":f"outputs/registration/{photo_id}/projected_components.json",
                                           "classical_match":cv.get("match"),"classical_decision":cv["decision"]},
                    "reference_assisted":{"status":status if supported_ref else None,"supplementary_evidence":ref,
                                          "policy":"Experimental appearance evidence only."}})
    verify_contract(records)
    write(OUT/"inspection.json",{"schema_version":1,"coordinate_system":"original photograph pixels; exclusive box maxima",
                                  "records":records,"status_counts":dict(Counter(r["final_status"] for r in records))})
    write(OUT/"runtime.json",{"runtime_seconds":perf_counter()-started,"peak_working_set_bytes":peak_working_set()})
    print(len(records),Counter(r["final_status"] for r in records))


def verify_contract(records):
    ids = {r["component_id"] for r in records}
    if len(records) != 160 or len(ids) != len(records) or any(r["final_status"] not in STATUSES for r in records):
        raise ValueError("Invalid full dataset inspection contract")
    if any(not r["cad_geometry"]["area_px"] and r["final_status"] != "NOT_ASSESSABLE" for r in records):
        raise ValueError("Zero-area status mismatch")


def error_stats(values):
    return {"count":len(values),"mean_px":mean(values) if values else None,
            "median_px":median(values) if values else None,"max_px":max(values) if values else None}


def evaluate():
    predictions = {r["component_id"]:r for r in read(OUT/"inspection.json")["records"]}
    cases = {r["component_id"]:r for r in read(DEST/"review_index.json")["entries"]}
    annotations = validate(read(DEST/"reviewed_annotations.json"),cases)
    baseline = {r["component_id"]:r for r in read(GEOMETRY/"automatic_predictions.json")["entries"]}
    old = read(OUTPUTS/"step7b/fusion/predictions.json")
    old_rows = {r["component_id"]:r["status"] for r in old["development"] + old.get("unlabelled", [])}
    previous = {r["component_id"]:r for r in read(BASELINE/"inspection.json")["records"]}
    rows = []
    for key, label in annotations.items():
        if label["status"] is None:
            continue
        record = predictions[key]
        manual = label[CENTER] if label.get("localization_verified") else None
        point = record["localization"]["center_xy"]
        prev = baseline.get(key,{}).get("centers",{}).get("identity",{}).get("A")
        occ = record["occupancy_evidence"] or {}
        rows.append({"component_id":key,"reviewed":label["status"],"predicted":record["final_status"],
                     "pre_correction_status":previous[key]["final_status"],"baseline_step7b":old_rows.get(key),"occupancy":occ.get("occupancy"),
                     "reference_assisted":record["reference_assisted"]["status"],"center":point,"verified_center":manual,
                     "candidate_error_px":dist(record["localization"]["corroborated_candidate_xy"],manual) if manual is not None and record["localization"].get("corroborated_candidate_xy") is not None else None,
                     "error_px":dist(point,manual) if point is not None and manual is not None else None,
                     "previous_identity_error_px":dist(prev,manual) if prev is not None and manual is not None else None})
    paired = [r for r in rows if r["error_px"] is not None and r["previous_identity_error_px"] is not None]
    ref_rows = [r | {"predicted":r["reference_assisted"]} for r in rows if r["reference_assisted"] is not None]
    occupancy_rows = [r | {"predicted":{"OCCUPIED":"PRESENT","EMPTY":"ABSENT"}.get(r["occupancy"],"UNCERTAIN")} for r in rows]
    write(OUT/"evaluation.json",{"development_only":True,"rows":rows,"cad_only":summarize(rows),
          "site_occupancy_diagnostic":summarize(occupancy_rows),
          "optional_reference_coverage":len(ref_rows),"optional_reference":summarize(ref_rows),
          "localization":error_stats([r["error_px"] for r in rows if r["error_px"] is not None]),
          "paired_previous_identity":error_stats([r["previous_identity_error_px"] for r in paired]),
          "paired_selected":error_stats([r["error_px"] for r in paired]),"bbox_iou":"unavailable"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("predict","evaluate"))
    parser.add_argument("--reference",action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(4)
    if args.stage == "predict":
        predict(args.reference)
    else:
        evaluate()
