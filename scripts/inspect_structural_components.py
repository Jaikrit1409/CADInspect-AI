"""Export native structural geometry from the independent review crop index."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import re
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.config import read_json, require_fields, resolve_input
from cadinspect.image_io import write_artifact
from cadinspect.structural_matching import StructuralConfig, inspect_structure
from scripts.run_dinov2_pilot import peak_working_set


DEFAULT_DINO = Path("outputs/step7a/dinov2/pilot_results.json")


def load_image(root, relative, *, binary=False):
    with Image.open(resolve_input(root, Path(relative))) as image:
        return np.array(image.convert("1") if binary else image)


def dino_supplement(record, cap, min_patches):
    if record is None:
        return None
    row = next((item["cad_to_photo"] for item in record["resolutions"] if item["input_cap"] == cap), None)
    if row is None:
        return None
    spatial = row["spatial_at_best"]
    minimum = min(row["reference_target_patches"], row["search_target_patches"])
    reject = ("insufficient_target_patch_support" if minimum < min_patches or spatial is None
              or spatial["comparable_patches"] < min_patches else "no_bounded_patch_search"
              if row["available_patch_radius"] <= 0 else None)
    return {
        "cap": cap, "global_cosine": row["global_cosine"], "masked_cosine": row["masked_cosine"],
        "reference_target_patches": row["reference_target_patches"],
        "search_target_patches": row["search_target_patches"],
        "spatial": spatial if reject is None else None,
        "displacement_native_xy": row["displacement_native_xy"] if reject is None else None,
        "spatial_rejection": reject,
    }


def overlay(photo, mask, valid, row):
    rgb = photo[:, :, :3].copy()
    rgb[~valid] = (.55*rgb[~valid] + .45*np.array((164,95,184))).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, contours, -1, (104, 221, 244), 1)
    canvas = Image.fromarray(rgb)
    draw = ImageDraw.Draw(canvas)
    if row.boundary:
        draw.point(row.boundary.observed_edge_xy, fill="#f6f1a1")
    for line in row.structural_lines_xyxy:
        draw.line(line, fill="#a7c6ff", width=2)
    for entries, tone in ((row.component_candidates, "#c1a9fd"), (row.mounting_candidates, "#f4bd67")):
        for item in entries:
            points = item.contour.outline_xy
            draw.line((*points, points[0]), fill=tone, width=2)
            if item.inner:
                inner = item.inner.outline_xy
                draw.line((*inner, inner[0]), fill=tone, width=1)
            x,y = item.contour.center_xy
            draw.line((x-3,y,x+3,y),fill=tone)
            draw.line((x,y-3,x,y+3),fill=tone)
    for x,y in row.structural_corners_xy:
        draw.rectangle((x-2,y-2,x+2,y+2),outline="#a7c6ff")
    return canvas


def index_evidence(path, key):
    if path is None:
        return {}
    result = {}
    for row in read_json(path)[key]:
        identifier = row["component_id"]
        if identifier in result:
            raise ValueError(f"Duplicate supplementary evidence for {identifier}")
        result[identifier] = row
    return result


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=Path("outputs/step7a/independent_review"))
    parser.add_argument("--output", type=Path, default=Path("outputs/step7b/structural"))
    parser.add_argument("--settings", type=Path, default=Path("configs/structural_inspection.json"))
    parser.add_argument("--dino-results", type=Path, help="Optional saved 448-cap evidence")
    parser.add_argument("--without-dino", action="store_true")
    parser.add_argument("--real-reference-evidence", type=Path)
    args = parser.parse_args(argv)
    initial = perf_counter()
    review, output = args.review.resolve(), args.output.resolve()
    if (not output.is_relative_to(Path("outputs").resolve())
            or output == review or output.is_relative_to(review)):
        parser.error("Write under outputs/ outside the review package")
    output.mkdir(parents=True, exist_ok=True)
    visuals = resolve_input(output, Path("overlays"))
    visuals.mkdir(exist_ok=True)
    settings = read_json(args.settings)
    require_fields(settings, ("version", "structural", "dino_cap", "dino_min_target_patches"))
    if settings["version"] != 1 or settings["dino_min_target_patches"] < 3:
        parser.error("Unsupported settings version or DINO support below three patches")
    config = StructuralConfig(**settings["structural"])
    cv2.setNumThreads(4)
    rows = read_json(review/"review_index.json")["entries"]
    dino_path = args.dino_results or (DEFAULT_DINO if DEFAULT_DINO.is_file() else None)
    deep = index_evidence(None if args.without_dino else dino_path, "cases")
    comparisons = index_evidence(args.real_reference_evidence, "entries")
    results = []
    used = set()

    for item in rows:
        identifier = item["component_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+--[0-9]{3}",identifier) or identifier in used:
            raise ValueError(f"Unsafe or duplicate component identifier: {identifier!r}")
        used.add(identifier)
        t0 = perf_counter()
        assets = item["native"]
        photo = load_image(review, assets["real_context"])
        valid = load_image(review, assets["valid_alpha"], binary=True)
        expected = load_image(review, assets["expected_mask"], binary=True)
        if photo.ndim == 3 and photo.shape[2] == 4:
            valid &= photo[:,:,3] == 255
        x,y,u,v = item["search_bbox_xyxy_exclusive"]
        a,b,c,d = item["expected_bbox_xyxy_exclusive"]
        if (not (x <= a < c <= u and y <= b < d <= v)
                or photo.shape[:2] != (v-y,u-x) or expected.shape != (d-b,c-a)):
            raise ValueError(f"Invalid expected/native crop geometry for {identifier}")
        mask = np.zeros((v-y,u-x), dtype=bool)
        mask[b-y:d-y,a-x:c-x] = expected
        radius = min(config.max_search_px,max(a-x,b-y,u-c,v-d))
        row = inspect_structure(item["name"], photo, mask, valid, radius=radius, config=config)
        extraction_seconds = perf_counter()-t0
        target = resolve_input(visuals, Path(f"{identifier}.png"))
        write_artifact(target,overlay(photo,mask,valid,row))
        results.append({
            "component_id":identifier, "name":item["name"], "crop_origin_native_xy":(x,y),
            "crop_size_wh":(u-x,v-y), "expected_bbox_native":(a,b,c,d),
            "native_invalid_pixels":int(np.count_nonzero(mask & ~valid)),
            "structural_evidence":asdict(row),
            "dino_supplement":dino_supplement(deep.get(identifier), settings["dino_cap"],
                                             settings["dino_min_target_patches"]),
            "optional_real_reference_evidence":comparisons.get(identifier),
            "overlay":target.relative_to(output).as_posix(), "extraction_seconds":extraction_seconds,
        })
        print(f"{identifier} {row.family.value} {row.cue_summary}", flush=True)

    report = {
        "coordinate_system":"crop-local xy; add crop origin for native coordinates; exclusive bbox maxima",
        "interpretation":"Structural candidate evidence only; physical decisions remain unresolved.",
        "settings":settings, "cases":results,
        "family_counts":Counter(row["structural_evidence"]["family"] for row in results),
        "summary_counts":Counter(row["structural_evidence"]["cue_summary"] for row in results),
        "extraction_seconds":sum(row["extraction_seconds"] for row in results),
        "wall_seconds":perf_counter()-initial, "peak_working_set_bytes":peak_working_set(),
    }
    write_artifact(output/"structural_evidence.json",report)
    print(f"{len(results)} cases | {report['wall_seconds']:.3f} s | {report['peak_working_set_bytes']} bytes peak")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
