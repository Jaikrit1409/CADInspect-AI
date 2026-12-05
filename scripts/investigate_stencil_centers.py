"""Generate geometry-only predictions and separately evaluate reviewed centers."""
import argparse
from math import dist, hypot
from statistics import mean, median
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.component_taxonomy import classify_name
from cadinspect.local_registration import LocalConfig, refine
from cadinspect.stencil_centers import HARDWARE, analyze
from scripts.evaluate_localization import validate
from scripts.prepare_localization_review import CENTER, DEST, OUTPUTS, RAW, ROOT, read, write
from scripts.register_local_sites import native_crop, pixels, window

OUT = OUTPUTS / "step7d/dominant_stencil"
PRIOR = OUTPUTS / "step7c/local_registration"
STRATEGIES = "ABCDEF"


def region_data(mask, record):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    by_box = {}
    for i in range(1, count):
        x,y,w,h,area = map(int, stats[i])
        tile = (labels[y:y+h, x:x+w] == i).astype(np.uint8)
        contours, _ = cv2.findContours(tile, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        perimeter = sum(cv2.arcLength(c, True) for c in contours)
        by_box[(x,y,x+w,y+h,area)] = (i, perimeter)
    rows = sorted(record["regions"], key=lambda r: -r["area_px"])
    if len(rows) != count-1:
        raise ValueError("Extraction artifact differs from the raw mask")
    ordered = [by_box[(*r["bbox_xyxy_exclusive"], r["area_px"])] for r in rows]
    return labels, ordered


def project(point, matrix, size):
    if point is None or matrix is None:
        return None
    value = matrix @ [*point, 1.]
    if abs(value[2]) < 1e-9:
        return None
    x, y = value[:2]/value[2]
    return [float(x), float(y)] if 0 <= x < size[0] and 0 <= y < size[1] else None


def registration(photo_id, number):
    folder = OUTPUTS/"registration"/photo_id
    data = read(folder/"registration.json")
    selected = data.get("selected") or {}
    fit = next((r.get("matrix") for r in data["attempts"] if
                (r["method"], r["model"]) == (selected.get("method"), selected.get("model"))), None)
    row = next(r for r in read(folder/"projected_components.json")["components"] if r["reference_stencil"] == number)
    box = row["bbox_xyxy_exclusive"]
    return (np.asarray(fit) if fit is not None else None), box


def overlay(path, cad, photo, labels, ordered, record, result):
    box = record["bbox_xyxy_exclusive"]
    x,y,u,v = box
    tiles = [Image.fromarray(cad[y:v, x:u]).convert("RGB"), Image.fromarray(photo).convert("RGB")]
    labels = labels[y:v, x:u]
    colors = np.array([[90+(i*71)%165, 65+(i*53)%190, 90+(i*31)%165] for i in range(len(ordered)+1)])
    colors[1] = [70,255,180]
    lookup = np.zeros(len(ordered)+1, int)
    for rank,(value,_) in enumerate(ordered, 1):
        lookup[value] = rank
    rgb = np.array(tiles[0])
    selected = labels != 0
    rgb[selected] = (.4*rgb[selected]+.6*colors[lookup[labels[selected]]]).astype(np.uint8)
    tiles[0] = Image.fromarray(rgb)
    for tile in tiles:
        tile.thumbnail((900,700))
    canvas = Image.new("RGB", (1840,760), "#162331")
    pen = ImageDraw.Draw(canvas)
    palette = ("white","#ffde59","#ff8a65","#7dff71","#62dcff","#ff63e0")
    for i,(tile, name) in enumerate(zip(tiles, ("Complete CAD stencil | mint = largest region", "Original photograph | global projections"))):
        offset = 10+i*910
        canvas.paste(tile,(offset,29))
        pen.text((offset,8),name,fill="white")
        if i == 0:
            pen.rectangle((offset,29,offset+tile.width-1,28+tile.height),outline="white")
        points = result["centers"]["identity" if i == 0 else "global"]
        size = (u-x,v-y) if i == 0 else photo.shape[:2][::-1]
        origin = (x,y) if i == 0 else (0,0)
        for idx,(key,point) in enumerate(points.items()):
            if point is None:
                continue
            a,b = [((point[k]-origin[k])*tile.size[k]/size[k]) for k in range(2)]
            a,b = a+offset,b+29
            r = 4+idx*2
            pen.ellipse((a-r,b-r,a+r,b+r),outline=palette[idx],width=2)
            pen.text((a+r,b+r),key,fill=palette[idx])
        alternatives = result["candidate_centers"]["identity" if i == 0 else "global"]
        for n, point in enumerate(alternatives, 1):
            a,b = [(point[k]-origin[k])*tile.size[k]/size[k] for k in range(2)]
            pen.text((offset+a+5,29+b-15),f"F{n}",fill="#ff63e0")
    pen.text((10,740),"A union box  |  B union centroid  |  C largest box  |  D largest centroid  |  E cluster  |  F guarded cluster",fill="white")
    canvas.save(path)


def predict():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"overlays").mkdir(exist_ok=True)
    manifest = read(ROOT/"configs/dataset_manifest.json")
    cases = read(DEST/"review_index.json")["entries"]
    config = LocalConfig(**read(ROOT/"configs/local_registration.json"))
    prior = {r["component_id"]:r for r in read(PRIOR/"automatic_predictions.json")["entries"]}
    inventory, results = [], []
    for assembly in manifest["assemblies"]:
        key = assembly["id"]
        cad, raw = pixels(RAW/assembly["cad"]), pixels(RAW/assembly["mask"])
        raw = raw[:,:,0] if raw.ndim == 3 else raw
        records = read(OUTPUTS/"components"/key/"components.json")["components"]
        photos = {}
        for record in records:
            number = record["stencil_value"]
            mask = raw == number
            labels, ordered = region_data(mask, record)
            family = str(classify_name(record["name"]))
            geometry = analyze(record, family, [pair[1] for pair in ordered])
            inventory.append({"assembly":key,"stencil":number,"name":record["name"],"family":family,
                              "area_px":record["area_px"],"combined_bbox":record["bbox_xyxy_exclusive"],
                              "combined_centroid":record["centroid_xy"],**geometry})
            if not ordered:
                continue
            for case in cases:
                identifier = case["component_id"]
                photo_id, stencil = identifier.rsplit("--",1)
                if photo_id.split("__")[0] != key or int(stencil) != number:
                    continue
                if photo_id not in photos:
                    photos[photo_id] = pixels(DEST/case["photo"])
                photo = photos[photo_id]
                size = case["image_size_wh"]
                matrix, expected = registration(photo_id, number)
                existing = prior[identifier]["centers_xy"]
                identity = {k:geometry["strategies"].get(k) if list(raw.shape[::-1]) == size else None
                            for k in STRATEGIES}
                global_points = {k:project(geometry["strategies"].get(k), matrix, size) for k in STRATEGIES}
                global_points["A"] = existing["registration"]
                local = dict.fromkeys(STRATEGIES)
                local["A"] = existing["local"]
                diagnostics = {"A":prior[identifier]["local"]["reason"]}
                cache = {}
                if family in HARDWARE and matrix is not None:
                    extent = geometry["clusters"][0]["box"]
                    w,h = extent[2]-extent[0],extent[3]-extent[1]
                    size_px = (w*h)**.5
                    half = min(config.crop_half_limit_px, max(110,int(.95*max(w,h))+config.radius_px+24))
                    for mode in STRATEGIES[1:]:
                        point = global_points[mode]
                        if point is None:
                            continue
                        cache_key = tuple(point)
                        if cache_key not in cache:
                            bounds = window(point,half,size)
                            origin = np.asarray(bounds[:2])
                            images = native_crop(photo,cad,mask,matrix,bounds)
                            fit = refine(*images,np.asarray(point)-origin,size_px,hardware=True,config=config)
                            center = fit["center_xy"]
                            cache[cache_key] = ((np.asarray(center)+origin).tolist() if center is not None else None,
                                                fit["reason"])
                        local[mode],diagnostics[mode] = cache[cache_key]
                candidates = [c["center"] for c in geometry["candidates"]]
                result = {"component_id":identifier,"expected_box":expected,"ambiguous":geometry["ambiguous"],
                          "centers":{"identity":identity,"global":global_points,"local":local},
                          "candidate_centers":{"identity":candidates if identity["A"] is not None else [],
                            "global":[p for c in candidates if (p:=project(c,matrix,size)) is not None]},
                          "local_states":diagnostics}
                results.append(result)
                overlay(OUT/"overlays"/f"{identifier}.png",cad,photo,labels,ordered,record,result)
    write(OUT/"region_inventory.json",{"entries":inventory})
    write(OUT/"automatic_predictions.json",{"entries":results})
    print(f"{len(inventory)} definitions, {len(results)} automatic case rows")


def stats(errors):
    return {"coverage":len(errors),"mean_px":mean(errors) if errors else None,
            "median_px":median(errors) if errors else None,"max_px":max(errors) if errors else None}


def evaluate():
    automatic = read(OUT/"automatic_predictions.json")["entries"]
    cases = {r["component_id"]:r for r in read(DEST/"review_index.json")["entries"]}
    reviewed = validate(read(DEST/"reviewed_annotations.json"), cases)
    results = []
    for row in automatic:
        annotation = reviewed.get(row["component_id"],{})
        center = annotation.get(CENTER)
        if not annotation.get("localization_verified") or center is None:
            continue
        box = row["expected_box"]
        diagonal = hypot(box[2]-box[0],box[3]-box[1]) if box else None
        methods = {}
        for projection, points in row["centers"].items():
            baseline = dist(points["A"],center) if points["A"] is not None else None
            methods[projection] = {}
            for method, point in points.items():
                error = dist(point,center) if point is not None else None
                change = baseline-error if baseline is not None and error is not None else None
                methods[projection][method] = {"center":point,"error_px":error,"original_center":points["A"],
                    "original_error_px":baseline,"improvement_px":change,
                    "improvement_pct":100*change/baseline if change is not None and baseline else None,
                    "normalized_error":error/diagonal if error is not None and diagonal else None,
                    "state":"returned" if point is not None else "unavailable_or_abstained"}
        oracle = {}
        for projection, points in row["candidate_centers"].items():
            closest = min(points,key=lambda p:dist(p,center),default=None)
            oracle[projection] = {"center":closest,"error_px":dist(closest,center) if closest else None}
        results.append({"component_id":row["component_id"],"verified_center":center,"ambiguous":row["ambiguous"],
                        "local_states":row["local_states"],"methods":methods,"closest_candidate_oracle":oracle})
    summaries = {}
    for projection in ("identity","global","local"):
        summaries[projection] = {}
        for method in STRATEGIES:
            rows = [r["methods"][projection][method] for r in results]
            pairs = [r for r in rows if r["improvement_px"] is not None]
            summaries[projection][method] = stats([r["error_px"] for r in rows if r["error_px"] is not None]) | {
                "paired_candidate":stats([r["error_px"] for r in pairs]),
                "paired_original":stats([r["original_error_px"] for r in pairs])}
    write(OUT/"evaluation.json",{"entries":results,"summary":summaries,"bbox_iou":"unavailable"})
    print(f"{len(results)} verified centers evaluated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict","evaluate"))
    if parser.parse_args().stage == "predict":
        cv2.setNumThreads(4)
        predict()
    else:
        evaluate()
