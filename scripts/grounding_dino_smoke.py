"""Run the isolated Grounding DINO Tiny smoke test with a pinned local snapshot."""

import argparse
import ctypes
from ctypes import wintypes
from importlib.metadata import distributions
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/step7f/environment"
REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
MODEL = ROOT / "models/grounding-dino-tiny" / REVISION
RAW = ROOT / "data/raw/AI_sample_CAD"
VOCABULARY = ("hexagonal nut", "metal bolt head", "screw", "circular metal washer",
              "empty mounting hole", "rectangular metal cover plate", "metal enclosure")
PROMPT = ". ".join(VOCABULARY) + "."
BOX_THRESHOLD = .30
TEXT_THRESHOLD = .25
CASES = (
    ("full", "TestCase2/BG_00.png", None, "Full original photograph"),
    ("cover", "TestCase2/BG_00.png", (990, 575, 1965, 1370), "Padded identity CAD box of side cover, stencil 002"),
    ("hex", "TestCase2/BG_00.png", (990, 1080, 1290, 1390), "Crop around guarded CAD centroid of bolt, stencil 028"),
    ("washer", "BG_00.png", (2650, 855, 2950, 1155), "Crop around guarded CAD center of washer, stencil 010"),
    ("opening", "TestCase2/BG_00.png", (982, 568, 1283, 869), "Crop around guarded CAD centroid of bolt site, stencil 030"),
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def native_box(box, crop, size):
    """Validate and clip crop coordinates, then translate into original photo pixels."""
    x, y, right, bottom = crop
    if not (0 <= x < right <= size[0] and 0 <= y < bottom <= size[1]):
        raise ValueError("Crop outside image")
    a, b, c, d = box
    if not all(map(math.isfinite, box)) or c <= a or d <= b:
        raise ValueError("Nonfinite or reversed prediction box")
    bounds = [max(x, a+x), max(y, b+y), min(right, c+x), min(bottom, d+y)]
    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        raise ValueError("Prediction box lies outside the crop")
    return bounds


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

    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = wintypes.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    counters = Counters()
    return counters.peak if query(process(), ctypes.byref(counters), ctypes.sizeof(counters)) else None


def physical_memory_bytes():
    class Memory(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
            (name, ctypes.c_uint64) for name in ("physical", "free", "page", "free_page", "virtual", "free_virtual", "extra")
        ]

    memory = Memory()
    memory.length = ctypes.sizeof(memory)
    return memory.physical if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)) else None


def render(tile, detections, crop, path):
    image = tile.copy()
    pen = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(12, min(tile.size)//100))
    for row in detections:
        x, y, u, v = row["box_native_xyxy"]
        region = (max(0, round(x-crop[0])), max(0, round(y-crop[1])),
                  min(tile.width-1, round(u-crop[0])), min(tile.height-1, round(v-crop[1])))
        pen.rectangle(region, outline="#ffda67", width=max(2, min(tile.size)//400))
        label = f'{row["label"] or "[unlabeled]"} {row["score"]:.2f}'
        pen.text((region[0]+2, region[1]+2), label, fill="white", font=font, stroke_width=2, stroke_fill="black")
    image.save(path)


def infer(torch, model, processor, case, device, *, prompt=None, prepared_tile=None):
    key, src, crop, provenance = case
    with Image.open(RAW / src) as photo:
        size = photo.size
        crop = crop or (0, 0, *size)
        tile = photo.crop(crop).convert("RGB") if prepared_tile is None else prepared_tile
    if tile.size != (crop[2]-crop[0], crop[3]-crop[1]):
        raise ValueError("Prepared tile dimensions differ from the native crop")
    inputs = processor(images=tile, text=PROMPT if prompt is None else prompt, return_tensors="pt").to(device)
    if device == "cuda":
        torch.cuda.synchronize()
    started = perf_counter()
    with torch.inference_mode():
        output = model(**inputs)
        if device == "cuda":
            torch.cuda.synchronize()
    inference_seconds = perf_counter()-started
    probabilities = output.logits[0].sigmoid()
    if not torch.isfinite(probabilities).all() or not torch.isfinite(output.pred_boxes).all():
        raise ValueError("Model returned a nonfinite tensor")
    result, = processor.post_process_grounded_object_detection(
        output, inputs.input_ids, threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD,
        target_sizes=[(tile.height, tile.width)],
    )
    raw_scores = probabilities.amax(dim=-1)
    selection = raw_scores > BOX_THRESHOLD
    boxes = output.pred_boxes[0, selection]
    xyxy = torch.cat([boxes[:, :2]-boxes[:, 2:]/2, boxes[:, :2]+boxes[:, 2:]/2], dim=-1)
    expected = xyxy * xyxy.new_tensor([tile.width, tile.height, tile.width, tile.height])
    torch.testing.assert_close(result["boxes"], expected)
    torch.testing.assert_close(result["scores"], raw_scores[selection])
    detections = []
    for box, score, label in zip(result["boxes"].tolist(), result["scores"].tolist(), result["text_labels"], strict=True):
        detections.append({"box_crop_xyxy": box, "score": score, "label": label,
                           "box_native_xyxy": native_box(box, crop, size)})
    return tile, {"id": key, "image": (RAW / src).relative_to(ROOT).as_posix(), "crop_native_xyxy": crop,
                  "original_size_wh": size, "input_crop_size_wh": tile.size,
                  "model_input_hw": list(inputs.pixel_values.shape[-2:]), "provenance": provenance,
                  "inference_seconds": inference_seconds, "device": device,
                  "raw_query_max_scores": raw_scores.tolist(), "detections": detections,
                  "processor_box_coordinates_verified": True}


def main():
    wall_started = perf_counter()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", action="store_true", help="After CPU tests, try one batch-of-one CUDA crop")
    options = cli.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    OUT.mkdir(parents=True, exist_ok=True)
    overlay_dir = OUT / "overlays"
    overlay_dir.mkdir(exist_ok=True)
    torch.set_num_threads(6)

    start = perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False, use_fast=True)
    processor_seconds = perf_counter()-start
    start = perf_counter()
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        disable_custom_kernels=True,
    ).eval()
    model_seconds = perf_counter()-start
    if model.training or next(model.parameters()).device.type != "cpu":
        raise RuntimeError("Expected CPU evaluation mode")
    runs = []
    for case in CASES:
        tile, run = infer(torch, model, processor, case, "cpu")
        path = overlay_dir / (run["id"]+".png")
        render(tile, run["detections"], run["crop_native_xyxy"], path)
        runs.append(run | {"overlay": path.relative_to(ROOT).as_posix()})
        print(run["id"], len(run["detections"]), round(run["inference_seconds"], 3), flush=True)
    _, repeat = infer(torch, model, processor, CASES[-1], "cpu")
    repeat_match = repeat["detections"] == runs[-1]["detections"]
    if not repeat_match:
        raise ValueError("Offline repeat diverged from the first CPU result")
    cpu_peak = peak_working_set()

    gpu = {"requested": options.gpu, "cuda_available": torch.cuda.is_available(), "status": "not_run"}
    if gpu["cuda_available"]:
        free, total = torch.cuda.mem_get_info()
        gpu.update(name=torch.cuda.get_device_name(), available_bytes=free, total_bytes=total)
    if options.gpu and gpu["cuda_available"] and gpu["available_bytes"] >= 2 * 1024**3:
        torch.cuda.reset_peak_memory_stats()
        try:
            start = perf_counter()
            model.to("cuda")
            torch.cuda.synchronize()
            transfer = perf_counter()-start
            tile, run = infer(torch, model, processor, CASES[-1], "cuda")
            path = overlay_dir / "opening_cuda.png"
            render(tile, run["detections"], run["crop_native_xyxy"], path)
            score_diff = max(abs(a-b) for a, b in zip(run["raw_query_max_scores"],
                                                     repeat["raw_query_max_scores"], strict=True))
            gpu.update(status="passed", cpu_gpu_max_query_score_difference=score_diff,
                       transfer_seconds=transfer, run=run | {"overlay": path.relative_to(ROOT).as_posix()})
        except torch.cuda.OutOfMemoryError as failure:
            gpu.update(status="out_of_memory", error=str(failure))
        finally:
            gpu.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved())

    write_json(OUT/"smoke_predictions.json", {
        "revision": REVISION, "prompt": PROMPT, "box_threshold": BOX_THRESHOLD, "text_threshold": TEXT_THRESHOLD,
        "cpu": runs, "offline_repeat": repeat | {"same_detections": repeat_match}, "gpu": gpu,
    })
    write_json(OUT/"environment_report.json", {
        "python": sys.version, "executable": str(Path(sys.executable).resolve()),
        "packages": dict(sorted((d.metadata["Name"], d.version) for d in distributions())),
        "windows": list(sys.getwindowsversion()) if sys.platform == "win32" else None,
        "cpu": platform.processor(), "physical_ram_bytes": physical_memory_bytes() if sys.platform == "win32" else None,
        "disk_free_bytes": shutil.disk_usage(ROOT).free, "torch_cuda_runtime": torch.version.cuda,
        "processor_class": type(processor).__name__, "model_class": type(model).__name__, "model_eval": not model.training,
        "processor_load_seconds": processor_seconds, "model_load_seconds": model_seconds,
        "smoke_runtime_seconds": perf_counter()-wall_started,
        "cpu_threads": torch.get_num_threads(), "cpu_peak_working_set_bytes": cpu_peak,
        "process_peak_working_set_bytes": peak_working_set(),
        "pip_check": subprocess.check_output([sys.executable, "-m", "pip", "check"], text=True).strip(),
        "offline": True, "local_files_only": True, "trust_remote_code": False, "format": "safetensors",
    })


if __name__ == "__main__":
    main()
