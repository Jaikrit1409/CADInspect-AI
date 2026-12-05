"""Run the local DINOv2 CPU evidence pilot without physical labels or download logic."""

from argparse import ArgumentParser
from collections import defaultdict
import ctypes
from ctypes import wintypes
from dataclasses import asdict, replace
import hashlib
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.ai_inputs import BACKGROUND, INVALID, fit_native
from cadinspect.config import read_json, resolve_input
from cadinspect.dataset import Dataset
from cadinspect.deep_features import (
    DinoV2, FeatureConfig, PATCH, bounded_spatial_match, cosine_similarity, prepare_crop,
)
from cadinspect.image_io import write_artifact


REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
WEIGHT_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
RESOLUTIONS = (224, 448, 560)
DIAGNOSTIC = {
    "AI_sample_CAD--002", "AI_sample_CAD--028", "TestCase2--031",
    "AI_sample_CAD__TestImage--024", "AI_sample_CAD__TestImage2--002",
    "AI_sample_CAD__TestImage3--025",
}


class TimedDino(DinoV2):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.times = []

    def encode(self, crop):
        started = perf_counter()
        result = super().encode(crop)
        self.times.append(perf_counter() - started)
        return result


def peak_working_set():
    if sys.platform != "win32":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "peak", "working", "quota_peak_paged", "quota_paged",
                "quota_peak_nonpaged", "quota_nonpaged", "pagefile", "peak_pagefile",
            )
        ]

    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    query.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    return counters.peak if query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb) else None


def latency(values):
    return ({"count": len(values), "median_s": median(values), "min_s": min(values),
             "max_s": max(values), "sum_s": sum(values)} if values else {"count": 0})


def native_patch_center(x, y, origin, scale):
    """Map a zero-based feature index to the center of its native source footprint."""
    return (origin[0] + (x*PATCH + PATCH/2)/scale[0] - .5,
            origin[1] + (y*PATCH + PATCH/2)/scale[1] - .5)


def live_checks(model):
    yy, xx = np.mgrid[:56, :84]
    rgb = np.stack(((xx * 5) % 256, (yy * 7) % 256, (xx + 3*yy) % 256,
                    np.full(xx.shape, 255)), axis=-1).astype(np.uint8)
    target = np.zeros(xx.shape, dtype=bool)
    target[14:42, 14:56] = True
    rgb[:, 70:, 3] = 0
    prepared = prepare_crop(rgb, target)
    first, second = model.encode(prepared), model.encode(prepared)
    assert first.global_crop.shape == (384,) and first.patches.shape == (4, 6, 384)
    assert np.isfinite(first.global_crop).all() and np.isfinite(first.patches).all()
    assert not first.patch_valid[:, -1].any()
    assert np.count_nonzero(first.target_weights) == 6
    assert first.masked_global() is not None
    assert np.allclose(first.global_crop, second.global_crop, atol=1e-6, rtol=0)
    assert np.allclose(first.patches, second.patches, atol=1e-6, rtol=0)
    identical = cosine_similarity(first.global_crop, second.global_crop)
    assert identical >= .999999
    # Native patch column 1 and row 1 cover [14, 28) on each axis.
    assert native_patch_center(1, 1, (0, 0), prepared.scale_xy) == (20.5, 20.5)
    # Verify downscaled native geometry, including the pixel-center offset.
    half = prepare_crop(rgb, target, scale=.5)
    cx, cy = native_patch_center(0, 0, (20, 30), half.scale_xy)
    assert (cx, cy) == (33.5, 43.5)
    return {"checks": ["model_load", "cpu_inference", "feature_shapes", "finite_outputs",
                       "determinism", "identical_similarity", "alpha_mask", "native_mapping"],
            "global_shape": first.global_crop.shape, "spatial_shape": first.patches.shape,
            "determinism_atol": 1e-6,
            "max_absolute_delta": float(np.max(np.abs(first.patches-second.patches))),
            "identical_image_cosine": identical, "usable_target_patches": 6,
            "example_native_centers_xy": [(20.5, 20.5), (cx, cy)]}


def open_array(root, relative):
    with Image.open(resolve_input(root, Path(relative))) as handle:
        return np.array(handle)


def report_pair(reference, search, native_radius):
    fx, fy = reference.scale_xy
    patch_radius = math.floor(native_radius*min(fx, fy)/PATCH)
    result = bounded_spatial_match(reference, search, (0, 0), patch_radius)
    data = {
        "global_cosine": cosine_similarity(reference.global_crop, search.global_crop),
        "masked_cosine": cosine_similarity(reference.masked_global(), search.masked_global()),
        "available_patch_radius": patch_radius,
        "native_patch_stride_xy": (PATCH/fx, PATCH/fy),
        "reference_target_patches": int(np.count_nonzero(reference.target_weights)),
        "search_target_patches": int(np.count_nonzero(search.target_weights)),
        "spatial_at_best": asdict(result) if result is not None else None,
        "displacement_native_xy": (result.offset_xy_patches[0]/fx*PATCH,
                                   result.offset_xy_patches[1]/fy*PATCH)
                                  if result is not None and patch_radius > 0 else None,
        "unavailable_reason": ("fewer_than_three_comparable_patches" if result is None else
                               "search_radius_smaller_than_native_patch_stride" if patch_radius == 0 else None),
    }
    return data


def evidence_image(output, case, images, validity, mask, local_box, row):
    canvas = Image.new("RGB", (1230, 512), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), f"{case} | DINOv2 448-cap appearance comparison", fill="white",
              font=ImageFont.load_default(size=20))
    draw.text((12, 38), "Cyan: expected target | Lavender: estimated patch shift | Purple: invalid support",
              fill="#c7d3df", font=ImageFont.load_default(size=15))
    for i, (title, array) in enumerate(images.items()):
        x, y = 410*i, 75
        rgb = array[:, :, :3].copy()
        rgb[~validity[title]] = INVALID
        if title == "CAD context":
            rgb[mask] = (.32*np.asarray((110, 223, 244)) + .68*rgb[mask]).astype(np.uint8)
        picture = fit_native(Image.fromarray(rgb), 394)
        sx, sy = picture.width/rgb.shape[1], picture.height/rgb.shape[0]
        draw.text((x+8, y), title, fill="white", font=ImageFont.load_default(size=16))
        xo, yo = x+8+(394-picture.width)//2, y+26
        canvas.paste(picture, (xo, yo))
        a, b, c, d = local_box
        draw.rectangle((xo+a*sx, yo+b*sy, xo+(c-1)*sx, yo+(d-1)*sy), outline="#6edff4", width=2)
        match = row["cad_to_photo"]["displacement_native_xy"]
        if title == "Inspection photo" and match is not None:
            dx, dy = match
            draw.rectangle((xo+(a+dx)*sx, yo+(b+dy)*sy, xo+(c+dx-1)*sx, yo+(d+dy-1)*sy),
                           outline="#c6a9fc", width=2)
    write_artifact(output, canvas)


def analyze(args, model, dataset):
    review = args.review.resolve()
    cases = read_json(review/"review_index.json")["entries"]
    if len(cases) != 20:
        raise ValueError("The pilot uses the frozen 20-case independent review index")
    annotations = read_json(review/"annotation_template.json")["entries"]
    references = {r["component_id"]: r for r in read_json(review.parent/"real_reference_evidence.json")["entries"]}
    assemblies = {sample.id: sample for sample in dataset.manifest.assemblies}
    grouped = defaultdict(list)
    for row in cases:
        grouped[row["component_id"].split("--")[0]].append(row)
    result = []
    cache = args.output/"cache"
    cache_reads = 0

    def encode(input_image, target, valid, config):
        nonlocal cache_reads
        before = len(model.times)
        out = model.reference(prepare_crop(input_image, target, valid, config), cache)
        cache_reads += len(model.times) == before
        return out

    for photo_id, batch in grouped.items():
        cv_path = Path("outputs/inspection_cv")/photo_id
        cv = read_json(cv_path/"inspection.json")
        if not np.array_equal(cv["cad_to_real_matrix"], np.eye(3)):
            raise ValueError(f"Pilot shared-grid path requires Step 5 identity alignment for {photo_id}")
        cv_rows = {r["stencil_value"]: r for r in read_json(cv_path/"component_evidence.json")["components"]}
        sample = assemblies[cv["assembly_id"]]
        cad, _ = dataset.load_sample_image(sample, "cad")
        for item in batch:
            identifier = item["component_id"]
            assets = item["native"]
            x0, y0, x1, y1 = item["search_bbox_xyxy_exclusive"]
            a, b, c, d = item["expected_bbox_xyxy_exclusive"]
            local_box = a-x0, b-y0, c-x0, d-y0
            inspected = open_array(review, assets["real_context"])
            valid = open_array(review, assets["valid_alpha"]).astype(bool)
            expected = open_array(review, assets["expected_mask"]).astype(bool)
            mask = np.zeros(valid.shape, dtype=bool)
            mask[b-y0:d-y0, a-x0:c-x0] = expected
            images = {"CAD context": cad[y0:y1, x0:x1], "Inspection photo": inspected}
            validity = {"CAD context": np.ones_like(valid), "Inspection photo": valid}
            if "primary_real_context" in assets:
                images["Primary photo"] = open_array(review, assets["primary_real_context"])
                validity["Primary photo"] = open_array(review, assets["primary_valid_alpha"]).astype(bool)
            cv_evidence = cv_rows[int(identifier.rsplit("--", 1)[1])]
            radius = cv_evidence["search_radius_px"]
            case_rows = []
            for cap in RESOLUTIONS:
                config = replace(model.config, max_side=cap)
                encoded = {role: encode(data, mask, validity[role], config) for role, data in images.items()}
                ref, photo = encoded["CAD context"], encoded["Inspection photo"]
                output = {
                    "input_cap": cap, "patch_grid_hw": ref.patch_valid.shape,
                    "scale_xy": ref.scale_xy, "native_context_origin_xy": (x0, y0),
                    "first_patch_center_native_xy": native_patch_center(0, 0, (x0, y0), ref.scale_xy),
                    "cad_to_photo": report_pair(ref, photo, radius),
                }
                if "Primary photo" in encoded:
                    primary = encoded["Primary photo"]
                    output["cad_to_primary"] = report_pair(ref, primary, radius)
                    output["primary_to_variant"] = report_pair(primary, photo, radius)
                if cap == 448 and identifier in DIAGNOSTIC:
                    focus_cad = encode(images["CAD context"], mask, mask, config)
                    focus_photo = encode(inspected, mask, mask & valid, config)
                    output["context_neutralization_control"] = {
                        "full_context_global": output["cad_to_photo"]["global_cosine"],
                        "outside_stencil_neutralized_global": cosine_similarity(
                            focus_cad.global_crop, focus_photo.global_crop),
                        "interpret_only_as_sensitivity": True,
                    }
                    evidence_image(args.output/"visuals"/f"{identifier}.png", identifier,
                                   images, validity, mask, local_box, output)
                case_rows.append(output)
            cv_best = cv_evidence["match"]["best"] if cv_evidence["match"] else None
            result.append({
                "component_id": identifier, "name": item["name"], "photo_id": photo_id,
                "native_crop_wh": [x1-x0, y1-y0], "cad_target_px": cv_evidence["cad_area_px"],
                "cad_regions": cv_evidence["region_count"], "invalid_target_px": item["alpha_invalid_pixels"],
                "valid_target_fraction": float((mask & valid).sum()/mask.sum()),
                "status": "evidence_only",
                "cv_baseline": {"status": cv_evidence["decision"]["status"],
                                "edge_similarity": cv_best["edge_similarity"] if cv_best else None,
                                "displacement_xy": cv_best["displacement_xy"] if cv_best else None,
                                "ambiguous": cv_evidence["match"]["ambiguous"] if cv_best else None},
                "native_change_evidence": references.get(identifier), "resolutions": case_rows,
            })
            print(identifier, "three resolution caps completed", flush=True)
    return {"cases": result, "reference_cache_hits": cache_reads,
            "independent_annotation_rows": len(annotations),
            "nonblank_independent_statuses": sum(row["status"] is not None for row in annotations)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--weights-sha256", required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/step7a/dinov2"))
    parser.add_argument("--review", type=Path, default=Path("outputs/step7a/independent_review"))
    parser.add_argument("--live-checks-only", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(Path("outputs").resolve()):
        parser.error("Place pilot outputs under outputs/")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"visuals").mkdir(exist_ok=True)
    import torch
    torch.set_num_threads(4)
    started = perf_counter()
    weight = Path("models/dinov2_vits14_pretrain.pth")
    model = TimedDino(Path("models/dinov2-source"), weight, REVISION, args.weights_sha256,
                      config=FeatureConfig(max_side=max(RESOLUTIONS)))
    load_seconds = perf_counter()-started
    checks = live_checks(model)
    checks.update(latency=latency(model.times), peak_working_set_bytes=peak_working_set(),
                  model_load_s=load_seconds, metadata=model.metadata,
                  checkpoint_bytes=weight.stat().st_size, source_url=WEIGHT_URL)
    write_artifact(args.output/"live_checks.json", checks)
    print("Live checks passed:", len(checks["checks"]), flush=True)
    if not args.live_checks_only:
        model.times.clear()
        dataset = Dataset.from_manifest(Path("configs/dataset_manifest.json"))
        report = analyze(args, model, dataset)
        report.update(latency=latency(model.times), peak_working_set_bytes=peak_working_set(),
                      wall_seconds=perf_counter()-started, metadata=model.metadata,
                      interpretation="Appearance and localization diagnostics only. No classification thresholds tuned.")
        write_artifact(args.output/"pilot_results.json", report)


if __name__ == "__main__":
    main()
