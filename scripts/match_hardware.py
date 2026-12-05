"""Freeze automatic reference discovery and run the separate human-center diagnostic."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.hardware_matching import MatchConfig, descriptor, recognize
from cadinspect.stencil_centers import HARDWARE
from scripts.evaluate_localization import validate
from scripts.prepare_localization_review import CENTER, DEST, OUTPUTS, ROOT, read, write
from scripts.recover_site_structure import native_site, summarize
from scripts.register_local_sites import alpha, pixels
from scripts.run_dinov2_pilot import peak_working_set

OUT = OUTPUTS/"step7d/hardware_matching"
GEOMETRY = OUTPUTS/"step7d/dominant_stencil"


def load_inputs():
    cases = {r["component_id"]:r for r in read(DEST/"review_index.json")["entries"]}
    shapes = {(r["assembly"],r["stencil"]):r for r in read(GEOMETRY/"region_inventory.json")["entries"]}
    predictions = {r["component_id"]:r for r in read(GEOMETRY/"automatic_predictions.json")["entries"]}
    return cases, shapes, predictions


def item(case, shapes, center, photo, provenance, config):
    key = case["component_id"]
    photo_id, number = key.rsplit("--", 1)
    assembly = photo_id.split("__")[0]
    geometry = shapes[assembly,int(number)]
    if geometry["family"] not in HARDWARE or not geometry.get("clusters") or center is None:
        return None, None
    cluster = geometry["clusters"][0]
    x,y,u,v = cluster["box"]
    width,height = u-x,v-y
    diameter = float(np.sqrt(width*height))
    crop, anchor, bounds = native_site(case, center, photo, diameter)
    evidence = descriptor(crop, alpha(crop), anchor, diameter, config)
    return {"id":key,"site_key":f"{assembly}--{number}","photo_id":photo_id,
            "family":geometry["family"],"name":geometry["name"],"center":center,
            "diameter":diameter,"aspect":width/height,"fill":cluster["area"]/(width*height),
            "ambiguous_geometry":geometry["ambiguous"],"crop_bounds":bounds,
            "provenance":provenance,"descriptor":evidence}, crop


def discover(cases, shapes, predictions, photos, config):
    """No annotation inputs. Preserve both projections and geometric alternatives."""
    rows = []
    eligible = []
    for key, case in cases.items():
        pred = predictions.get(key)
        row = {"id": key, "references": {}, "eligible": False}
        rows.append(row)
        if pred is None:
            row["reason"] = "no_geometry"
            continue
        row.update(ambiguous=pred["ambiguous"], alternatives=pred["candidate_centers"])
        for method in ("identity","global"):
            center = pred["centers"][method]["F"]
            ref, _ = item(case, shapes, center, photos[case["photo"]], method+" guarded geometry", config)
            row["references"][method] = ref
        # Prefer available global geometry. Identity remains a separate measurement.
        chosen = row["references"]["global"] or row["references"]["identity"]
        if not chosen or pred["ambiguous"]:
            row["reason"] = "no_unique_guarded_hardware_center"
        elif (not chosen["descriptor"]["appearance"] or
              chosen["descriptor"]["structural"]["occupancy"] != "OCCUPIED"):
            row["reason"] = "independent_structural_occupancy_support_missing"
        else:
            row["eligible"] = True
            row["reason"] = "guarded_geometry_and_structural_occupied_cue"
            eligible.append(chosen)
    selections = {}
    for row in rows:
        selections[row["id"]] = {method:recognize(target, eligible, config) if target else None
                                 for method,target in row["references"].items()}
    return rows, eligible, selections


def panel(path, target, reference, measured):
    tiles = [("Human-center target", target), ("Selected human reference", reference)]
    width = sum(im.shape[1] if im is not None else 310 for _,im in tiles)+30
    height = max(im.shape[0] for _,im in tiles if im is not None)+66
    board = Image.new("RGB",(max(width,550),height),"#162230")
    draw = ImageDraw.Draw(board)
    x = 10
    for label, image in tiles:
        draw.text((x,8),label,fill="white")
        if image is not None:
            board.paste(Image.fromarray(image[:,:,:3]),(x,28))
            x += image.shape[1]+10
        else:
            draw.text((x,43),"No compatible reference selected",fill="#ffc985")
    top = measured["reference"]
    detail = measured["reason"] if top is None else f'{top["id"]} | similarity {top["score"]:.3f}'
    draw.text((10,height-25), detail,fill="white")
    board.save(path)


def evaluate(cases, shapes, predictions, photos, config, eligible, selections):
    path = DEST/"reviewed_annotations.json"
    reviewed = validate(read(path), cases)
    targets, crops = {}, {}
    for key,row in reviewed.items():
        if row.get("localization_verified") and row.get(CENTER) is not None and row["status"] in {"PRESENT","ABSENT"}:
            case = cases[key]
            target, crop = item(case,shapes,row[CENTER],photos[case["photo"]],"verified human center",config)
            if target:
                targets[key],crops[key]=target,crop
    refs = [target | {"provenance":"human-confirmed occupied hardware and verified center"}
            for key,target in targets.items() if reviewed[key]["status"]=="PRESENT"]
    modes = {"cad_only_at_human_center":[],"automatic_references_at_human_center":[],"human_reference_oracle":[]}
    for key,target in targets.items():
        expected = "OCCUPIED" if reviewed[key]["status"]=="PRESENT" else "EMPTY"
        cad = target["descriptor"]["structural"]
        assisted = recognize(target,eligible,config)
        oracle = recognize(target,refs,config)
        for kind,measure in zip(modes,(cad,assisted,oracle)):
            modes[kind].append({"component_id":key,"reviewed_occupancy":expected,"center":target["center"],
                                **measure})
        top = oracle["reference"]
        panel(OUT/"panels"/f"{key}.png",crops[key],crops[top["id"]] if top else None,oracle)
    counts = {k:summarize(rows) for k,rows in modes.items()}
    gate = counts["human_reference_oracle"]
    passed = (gate["sites"] == 5 and gate["correct_definitive"] >= 4
              and gate["false_positives"] == gate["false_negatives"] == 0)
    write(OUT/"feature_measurements.json",{"targets":list(targets.values()),"human_reference_ids":[r["id"] for r in refs]})
    report = {"development_only":True,"gate_passed":passed,"summaries":counts,"modes":modes,
              "annotation_sha256":sha256(path.read_bytes()).hexdigest(),
              "automatic_evaluation_performed":passed}
    if passed:
        automatic = {}
        for method in ("identity","global"):
            modes_at_projection = {"cad_only":[],"automatic_reference_assisted":[]}
            for key,row in reviewed.items():
                if row["status"] is None:
                    continue
                pred = predictions.get(key) or {}
                point = pred.get("centers",{}).get(method,{}).get("F")
                expected = {"PRESENT":"OCCUPIED","ABSENT":"EMPTY"}.get(row["status"],"UNCERTAIN")
                center = row[CENTER] if row.get("localization_verified") else None
                error = float(np.linalg.norm(np.subtract(point,center))) if point is not None and center is not None else None
                measured = selections.get(key,{}).get(method)
                case = cases[key]
                target,_ = item(case,shapes,point,photos[case["photo"]],method,config)
                cad = target["descriptor"]["structural"] if target else None
                # A verified displacement is used only to flag a diagnostic mismatch after prediction.
                mismatch = error is not None and target and error > .25*target["diameter"]
                for mode,value in zip(modes_at_projection,(cad,measured)):
                    prediction = value["occupancy"] if value else "UNCERTAIN"
                    modes_at_projection[mode].append({"component_id":key,"reviewed_occupancy":expected,
                        "center":point,"error_px":error,"raw_prediction":prediction,
                        "occupancy":"UNCERTAIN" if mismatch else prediction,"evidence":value})
            automatic[method] = {k:{"entries":v,"summary":summarize([r for r in v if
                r["reviewed_occupancy"] in {"OCCUPIED","EMPTY"}])} for k,v in modes_at_projection.items()}
        write(OUT/"automatic_evaluation.json",automatic)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/hardware_matching.json")
    config = MatchConfig(**read(parser.parse_args().config))
    start = perf_counter()
    cv2.setNumThreads(4)
    (OUT/"panels").mkdir(parents=True,exist_ok=True)
    cases, shapes, predictions = load_inputs()
    photos = {path:pixels(DEST/path) for path in {case["photo"] for case in cases.values()}}
    rows, eligible, selections = discover(cases,shapes,predictions,photos,config)
    write(OUT/"reference_inventory.json",{"entries":rows,"eligible":[r["id"] for r in eligible]})
    write(OUT/"reference_selection.json",selections)
    # First access to reviewed labels and centers occurs after the discovery files are written.
    report = evaluate(cases,shapes,predictions,photos,config,eligible,selections)
    report.update(runtime_seconds=perf_counter()-start,peak_working_set_bytes=peak_working_set())
    write(OUT/"oracle_evaluation.json",report)
    print("Eligible automatic references:",len(eligible))
    print(report["summaries"],"gate:",report["gate_passed"])
    print(report["runtime_seconds"],report["peak_working_set_bytes"])


if __name__ == "__main__":
    main()
