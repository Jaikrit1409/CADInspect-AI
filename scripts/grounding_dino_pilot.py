"""Step 7F.2: Isolated class-specific detection pilot."""

import json
import os
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
)

if __package__:
    from . import grounding_dino_smoke as smoke
else:
    import grounding_dino_smoke as smoke

OUT = smoke.ROOT / "outputs/step7f/pilot"

PROMPTS = {
    "nut": "hexagonal metal nut.",
    "bolt": "metal bolt head.",
    "washer": "circular metal washer.",
    "opening": "empty mounting hole.",
    "cover": "rectangular metal cover plate.",
    "enclosure": "metal enclosure.",
    "screw": "screw.",
}

def main():
    started = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)

    processor = AutoProcessor.from_pretrained(
        smoke.MODEL,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )

    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        smoke.MODEL,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        disable_custom_kernels=True,
    ).eval()

    results = []
    original_prompt = smoke.PROMPT

    try:
        for case in smoke.CASES:
            for category, prompt in PROMPTS.items():
                smoke.PROMPT = prompt

                tile, result = smoke.infer(
                    torch, model, processor, case, "cpu"
                )

                result["prompt"] = prompt
                result["category"] = category
                result["box_threshold"] = smoke.BOX_THRESHOLD
                result["text_threshold"] = smoke.TEXT_THRESHOLD

                filename = f"{case[0]}__{category}.png"

                smoke.render(
                    tile,
                    result["detections"],
                    result["crop_native_xyxy"],
                    OUT / filename,
                )

                result["overlay"] = filename
                results.append(result)

                print(
                    case[0],
                    category,
                    len(result["detections"]),
                    round(result["inference_seconds"], 3),
                    flush=True,
                )

                smoke.write_json(
                    OUT / "partial_predictions.json",
                    results,
                )

    finally:
        smoke.PROMPT = original_prompt

    summary = {
        "revision": smoke.REVISION,
        "device": "cpu",
        "offline": True,
        "runs": len(results),
        "detections": sum(
            len(r["detections"]) for r in results
        ),
        "inference_seconds": sum(
            r["inference_seconds"] for r in results
        ),
        "wall_seconds": perf_counter() - started,
        "peak_working_set_bytes": smoke.peak_working_set(),
        "predictions": results,
    }

    smoke.write_json(
        OUT / "pilot_predictions.json",
        summary,
    )

    print(
        json.dumps(
            {k: v for k, v in summary.items()
             if k != "predictions"},
            indent=2,
        ),
        flush=True,
    )

if __name__ == "__main__":
    main()
