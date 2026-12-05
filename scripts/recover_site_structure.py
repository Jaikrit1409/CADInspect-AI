"""Create native mounting-site diagnostics and evaluate structural appearance."""
from argparse import ArgumentParser
from hashlib import sha256
from math import dist
from time import perf_counter
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.features import grayscale, visual_features
from cadinspect.site_structure import SiteConfig, describe_site
from scripts.evaluate_localization import validate
from scripts.prepare_localization_review import CENTER, DEST, OUTPUTS, ROOT, read, write
from scripts.run_dinov2_pilot import peak_working_set
from scripts.register_local_sites import alpha, pixels, window

OUTPUT = OUTPUTS / "step7c/structural_recovery"


def native_site(case, center, photo, diameter):
    bounds = window(center, max(32, round(diameter)), case["image_size_wh"])
    x, y, u, v = bounds
    return photo[y:v, x:u], np.asarray(center, dtype=float) - [x, y], bounds


def diagnostic_panel(path, crop, anchor, diameter, stencil):
    valid = alpha(crop)
    gray = grayscale(crop)
    fields = visual_features(crop, valid)
    magnitude = np.clip(fields.magnitude / max(1., np.percentile(fields.magnitude, 98)) * 255, 0, 255).astype(np.uint8)
    hsv = np.stack(((fields.orientation * (90 / np.pi)).astype(np.uint8),
                    np.full_like(gray, 220), magnitude), axis=2)
    orientation = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    low = cv2.Canny(cv2.GaussianBlur(fields.gray, (3, 3), .7), 20, 60)
    broad = cv2.Canny(cv2.GaussianBlur(fields.gray, (9, 9), 2), 25, 75)
    low[~fields.valid] = broad[~fields.valid] = 0
    tiles = [("Original photo", crop[:, :, :3]), ("Grayscale", gray), ("Locally normalized", fields.gray),
             ("Gradient magnitude", magnitude), ("Gradient orientation", orientation), ("Fine Canny", low),
             ("Broad Canny", broad), ("Valid alpha", valid.astype(np.uint8)*255),
             ("Exact CAD stencil (own grid)", stencil)]
    size = max(crop.shape[:2]) + 8
    board = Image.new("RGB", (3*size, 3*(size+21)), "#172230")
    pen = ImageDraw.Draw(board)
    for i, (name, array) in enumerate(tiles):
        x, y = i%3*size+4, i//3*(size+21)+4
        pen.text((x, y), name, fill="white")
        tile = Image.fromarray(array).convert("RGB")
        if i == 8:
            tile.thumbnail((size-8, size-8), Image.Resampling.NEAREST)
        board.paste(tile, (x, y+17))
        if i == 0:
            cx, cy = anchor + [x, y+17]
            radius = diameter/2
            pen.ellipse((cx-radius, cy-radius, cx+radius, cy+radius), outline="#4fffc1")
            pen.line((cx-5,cy,cx+5,cy), fill="#4fffc1")
            pen.line((cx,cy-5,cx,cy+5), fill="#4fffc1")
    board.save(path)


def inputs():
    cases = {r["component_id"]: r for r in read(DEST/"review_index.json")["entries"]}
    components = {}
    for assembly in {k.split("--")[0].split("__")[0] for k in cases}:
        components[assembly] = {r["stencil_value"]: r for r in
                                read(OUTPUTS/"components"/assembly/"components.json")["components"]}
    return cases, components


def nominal_size(case, components):
    photo, number = case["component_id"].rsplit("--", 1)
    record = components[photo.split("__")[0]][int(number)]
    dominant = max(record["regions"], key=lambda r: r["area_px"])
    x, y, u, v = dominant["bbox_xyxy_exclusive"]
    return float(np.sqrt((u-x)*(v-y))), record


def evidence_overlay(path, crop, measurement):
    canvas = Image.fromarray(crop[:, :, :3]).copy()
    pen = ImageDraw.Draw(canvas)
    cx, cy = measurement["center_xy"]
    r = measurement["nominal_diameter_px"]/2
    pen.ellipse((cx-r,cy-r,cx+r,cy+r), outline="#68fdd7", width=2)
    feature = measurement["features"] or {}
    rim = feature.get("rim")
    if rim:
        ellipse = np.zeros(crop.shape[:2], np.uint8)
        cv2.ellipse(ellipse, tuple(map(round, rim["center_xy"])), tuple(map(round, rim["radii_xy"])),
                    rim["angle_degrees"], 0, 360, 1, 2)
        rgb = np.array(canvas)
        rgb[ellipse != 0] = [255, 195, 70]
        canvas = Image.fromarray(rgb)
        pen = ImageDraw.Draw(canvas)
    polygon = feature.get("polygon")
    if polygon:
        vertices = [tuple(p) for p in polygon["vertices_xy"]]
        pen.line([*vertices, vertices[0]], fill="#fa6bd8", width=2)
    pen.line((cx-5,cy,cx+5,cy), fill="white")
    pen.line((cx,cy-5,cx,cy+5), fill="white")
    canvas.save(path)


def summarize(rows):
    return {
        "sites": len(rows), "correct_definitive": sum(r["occupancy"] == r["reviewed_occupancy"] for r in rows),
        "abstentions": sum(r["occupancy"] == "UNCERTAIN" for r in rows),
        "false_positives": sum(r["occupancy"] == "OCCUPIED" and r["reviewed_occupancy"] == "EMPTY" for r in rows),
        "false_negatives": sum(r["occupancy"] == "EMPTY" and r["reviewed_occupancy"] == "OCCUPIED" for r in rows),
    }


def compare(rows):
    comparisons = []
    for i, a in enumerate(rows):
        for b in rows[i+1:]:
            if a["photo_id"] != b["photo_id"]:
                continue
            ratio = b["nominal_diameter_px"]/a["nominal_diameter_px"]
            f, g = a["features"], b["features"]
            if not (.67 <= ratio <= 1.5 and f and g):
                continue
            first, second = f["radial_medians"], g["radial_medians"]
            centered = lambda profile: np.asarray(profile) - np.median(profile[-4:])
            comparisons.append({"pair": [a["component_id"], b["component_id"]], "size_ratio": ratio,
                                "interior_texture_delta": g["interior_texture_p90"] - f["interior_texture_p90"],
                                "annulus_centered_radial_mae": float(np.mean(np.abs(centered(first)-centered(second))))
                                if None not in first+second else None})
    return comparisons


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--panels-only", action="store_true")
    parser.add_argument("--config", type=Path, default=ROOT/"configs/site_structure.json")
    args = parser.parse_args()
    start = perf_counter()
    cv2.setNumThreads(4)
    cases, components = inputs()
    annotation = DEST/"reviewed_annotations.json"
    reviewed = [r for r in validate(read(annotation), cases).values()
                if r.get("localization_verified") and r.get(CENTER) is not None and r["status"] in {"PRESENT", "ABSENT"}]
    panels, overlays = OUTPUT/"panels", OUTPUT/"overlays"
    panels.mkdir(parents=True, exist_ok=True)
    overlays.mkdir(exist_ok=True)
    prior = {r["component_id"]: r for r in read(OUTPUTS/"step7c/local_registration/evaluation.json")["entries"]}
    config = SiteConfig(**read(args.config))
    oracle = []
    photos = {}
    for row in reviewed:
        key = row["component_id"]
        case = cases[key]
        diameter, record = nominal_size(case, components)
        photo_id = key.rsplit("--", 1)[0]
        if photo_id not in photos:
            photos[photo_id] = pixels(DEST/case["photo"])
        crop, anchor, bounds = native_site(case, row[CENTER], photos[photo_id], diameter)
        diagnostic_panel(panels/f"{key}.png", crop, anchor, diameter, pixels(DEST/case["stencil"]))
        if args.panels_only:
            continue
        measured = describe_site(crop, alpha(crop), anchor, diameter, config)
        evidence_overlay(overlays/f"{key}_oracle.png", crop, measured)
        oracle.append(measured | {"component_id": key, "photo_id": photo_id,
                                  "verified_center_native_xy": row[CENTER], "crop_bounds": bounds,
                                  "stencil_region_count": record["region_count"],
                                  "prior_oracle_cue": prior[key]["recognition_diagnostic"]["oracle_human_center"]["cue"],
                                  "reviewed_occupancy": "OCCUPIED" if row["status"] == "PRESENT" else "EMPTY"})
    if args.panels_only:
        return
    counts = summarize(oracle)
    # Require both occupancy classes, at least four correct sites, and no wrong definitive decision.
    correct_classes = {r["occupancy"] for r in oracle if r["occupancy"] == r["reviewed_occupancy"]}
    passed = (counts["correct_definitive"] >= 4 and correct_classes == {"OCCUPIED", "EMPTY"}
              and counts["false_positives"] == counts["false_negatives"] == 0)
    report = {"interpretation": "Human-center oracle development diagnostics only",
              "gate_passed": passed, "summary": counts, "entries": oracle,
              "annotation_sha256": sha256(annotation.read_bytes()).hexdigest()}
    write(OUTPUT/"feature_measurements.json", {"entries": oracle, "reference_comparisons": compare(oracle)})
    if passed:
        automatic = {}
        for method in ("identity", "registration", "local"):
            entries = []
            for row in oracle:
                key = row["component_id"]
                metric = prior[key]["methods"][method]
                point, error = metric["center_xy"], metric["error_px"]
                entry = {"component_id": key, "reviewed_occupancy": row["reviewed_occupancy"],
                         "center_xy": point, "error_px": error, "occupancy": "UNCERTAIN"}
                if point is not None:
                    image, anchor, _ = native_site(cases[key], point, photos[row["photo_id"]], row["nominal_diameter_px"])
                    measured = describe_site(image, alpha(image), anchor, row["nominal_diameter_px"], config)
                    # Diagnostic withholding follows comparison. Coordinates never enter feature extraction.
                    supported = error <= .25 * row["nominal_diameter_px"]
                    entry.update(raw_appearance=measured, localization_supported=supported,
                                 occupancy=measured["occupancy"] if supported else "UNCERTAIN")
                    evidence_overlay(overlays/f"{key}_{method}.png", image, measured)
                entries.append(entry)
            automatic[method] = {"entries": entries, "summary": summarize(entries)}
        write(OUTPUT/"automatic_recognition.json", {
            "interpretation": "Raw automatic evidence and separately reported development-only localization screening",
            "methods": automatic})
    report.update(runtime_seconds=perf_counter()-start, peak_working_set_bytes=peak_working_set())
    write(OUTPUT/"oracle_recognition.json", report)
    print(report["summary"], "gate passed:", passed, "seconds:", report["runtime_seconds"],
          "peak bytes:", report["peak_working_set_bytes"])


if __name__ == "__main__":
    main()
