"""Inference orchestration and revision-aware evidence caching."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

from .ai_evidence import parse_observation, response_schema
from .image_io import write_artifact
from .ollama_client import OllamaError


def eligibility(row):
    if row["cad_area_px"] <= 0:
        return "NOT_ASSESSABLE", "CAD reference has zero visible pixels."
    if not row.get("expected_bbox") or not row.get("search_bbox") or not row.get("valid_fraction"):
        return "NOT_ASSESSABLE", "Expected photo support is unavailable."
    if not {"cad_reference", "real_context", "valid_alpha", "expected_mask"} <= row.get("artifacts", {}).keys():
        return "NOT_ASSESSABLE", "Native image pair or validity evidence is unavailable."
    return None


def build_prompt(identifier, name, prepared, instructions):
    order = "The images are CAD first, photo second." if prepared.layout == "separate" else "In the composite, CAD is on the left and the photo is on the right."
    overlay = "Neutral target markers are visible." if prepared.target_overlay else "This control has no drawn target marker. Localize within the paired crops and keep ambiguity explicit."
    return (f"{instructions}\nComponent ID: {identifier}\nComponent name: {name}\n{order}\n{overlay}\n"
            f"Invalid-alpha fraction of native photo search crop: {prepared.invalid_fraction:.6f}.")


def cache_key(model, prompt_version, prompt, prepared, identifier, settings):
    value = {"model": asdict(model), "prompt_version": prompt_version, "prompt": prompt,
             "images": prepared.sha256, "native_images": prepared.native_sha256,
             "layout": prepared.layout, "max_side": prepared.max_side, "target_overlay": prepared.target_overlay,
             "component_id": identifier, "settings": asdict(settings),
             "schema": response_schema(identifier), "protocol_version": 1}
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def infer_component(client, model, prepared, identifier, name, prompt_config,
                    settings, cache: Path | None, *, resume=True, retries=1, repeat=False):
    prompt = build_prompt(identifier, name, prepared, prompt_config["instructions"])
    key = cache_key(model, prompt_config["version"], prompt, prepared, identifier, settings)
    path = cache / f"{key}.json" if cache is not None else None
    if path is not None and resume and not repeat and path.is_file():
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            attempts = record.get("attempts")
            if (record["cache_key"] == key and record["outcome"] == "VALID"
                    and isinstance(attempts, list) and attempts and attempts[-1]["code"] == "valid"):
                parse_observation(json.dumps(record["observation"]), identifier)
                return {**record, "cached": True, "current_wall_seconds": 0.}
        except (KeyError, ValueError, TypeError, OSError):
            pass

    started = perf_counter()
    attempts = []
    record = {"cache_key": key, "cached": False, "component_id": identifier,
              "outcome": "FAILED", "observation": None, "attempts": attempts,
              "prompt_version": prompt_config["version"], "model": asdict(model),
              "inference_settings": asdict(settings), "input_hashes": prepared.sha256}
    for attempt in range(retries + 1):
        tick = perf_counter()
        raw = None
        try:
            raw = client.generate(model.name, prompt, prepared.images, response_schema(identifier), settings)
            observation = parse_observation(raw["response"], identifier)
        except OllamaError as error:
            attempts.append({"code": error.code, "detail": str(error), "seconds": perf_counter()-tick})
            # A timed-out server request may still be running. Avoid a second request in that case.
            break
        except ValueError as error:
            attempts.append({"code": "invalid_structured_response", "detail": str(error),
                             "seconds": perf_counter()-tick, "raw_response": raw["response"][:2000],
                             "done_reason": raw.get("done_reason")})
        else:
            attempts.append({"code": "valid", "seconds": perf_counter()-tick,
                             **{key: raw[key] for key in ("done_reason", "total_duration", "load_duration",
                                 "prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration")
                                 if key in raw}})
            record.update(outcome="VALID", observation=asdict(observation))
            break
    record["wall_seconds"] = record["current_wall_seconds"] = perf_counter() - started
    if path is not None and record["outcome"] == "VALID" and not repeat:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_artifact(path, record)
    return record
