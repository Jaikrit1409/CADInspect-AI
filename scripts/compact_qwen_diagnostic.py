"""Run a six-case local Qwen diagnostic with no retries."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import monotonic

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.config import read_json
from cadinspect.image_io import write_artifact
from cadinspect.ollama_client import InferenceSettings, OllamaClient, OllamaError


CASES = (
    "AI_sample_CAD__TestImage--024", "AI_sample_CAD__TestImage2--002",
    "AI_sample_CAD__TestImage3--025", "TestCase2--031",
    "AI_sample_CAD--002", "AI_sample_CAD--028",
)
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["status", "evidence", "limitation"],
    "properties": {
        "status": {"type": "string", "enum": ["PRESENT", "ABSENT", "UNCERTAIN"]},
        "evidence": {"type": "string", "minLength": 1, "maxLength": 88},
        "limitation": {"type": "string", "enum": ["none", "occlusion", "quality", "alignment", "ambiguity"]},
    },
}


def validate(text):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate response key")
        return dict(pairs)

    value = json.loads(text, object_pairs_hook=unique)
    if not isinstance(value, dict) or value.keys() != SCHEMA["properties"].keys():
        raise ValueError("Expected exactly status, evidence, and limitation")
    for key in ("status", "limitation"):
        if value[key] not in SCHEMA["properties"][key]["enum"]:
            raise ValueError(f"Invalid {key}")
    if not isinstance(value["evidence"], str) or not value["evidence"].strip() or len(value["evidence"]) > 88:
        raise ValueError("Evidence must contain 1-88 characters")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=Path("outputs/inspection_ai"))
    parser.add_argument("--output", type=Path, default=Path("outputs/step7a/compact_qwen.json"))
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path("outputs").resolve()):
        parser.error("Place diagnostic output under outputs/")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    settings = InferenceSettings(num_predict=96)
    plan = {item["component_id"]: item for item in read_json(args.pilot_dir/"pilot_selection.json")["entries"]}
    client = OllamaClient(timeout=15)
    report = {"cases": CASES, "time_box_seconds": 600, "settings": asdict(settings),
              "thinking_requested": False, "schema": SCHEMA, "records": []}
    try:
        report["model"] = asdict(client.verify_model("qwen3-vl:2b-instruct"))
    except OllamaError as error:
        report["stop_reason"] = {"code": error.code, "detail": str(error)}
    for identifier in CASES:
        if "stop_reason" in report:
            break
        # A timeout terminates the diagnostic so a second request cannot overlap server work.
        remaining = 600 - (monotonic()-start)
        if remaining <= 65:
            report["stop_reason"] = {"code": "time_box"}
            break
        image = (args.pilot_dir/"prepared"/f"{identifier}__primary.png").read_bytes()
        client.timeout = 65
        prompt = (f"CAD left, photo right. Target: {plan[identifier]['name']}. Cyan is an expected"
                  " target marker. Purple is invalid. Judge only visible target evidence."
                  " Use UNCERTAIN for unresolved location, identity, or visibility."
                  " Return only JSON. Evidence: one short phrase.")
        tick = monotonic()
        row = {"component_id": identifier, "image_sha256": hashlib.sha256(image).hexdigest(),
               "validation": "failed", "observation": None}
        try:
            raw = client.generate(report["model"]["name"], prompt, [image], SCHEMA, settings)
            row.update({key: raw.get(key) for key in (
                "done_reason", "eval_count", "prompt_eval_count", "total_duration", "load_duration")})
            row["thinking_characters"] = len(raw.get("thinking") or "")
            row["raw_response"] = raw["response"]
            row["observation"] = validate(raw["response"])
            row["validation"] = "valid"
        except OllamaError as error:
            row["failure"] = {"code": error.code, "detail": str(error)}
            if error.code in {"timeout", "unavailable"}:
                report["stop_reason"] = row["failure"]
        except ValueError as error:
            row["failure"] = {"code": "invalid_json_schema", "detail": str(error)}
        row["wall_seconds"] = monotonic()-tick
        report["records"].append(row)
        write_artifact(args.output, report)
        print(identifier, row["validation"], row.get("done_reason"), round(row["wall_seconds"], 2), flush=True)
    report["elapsed_seconds"] = monotonic()-start
    report["withheld"] = CASES[len(report["records"]):]
    report["valid_count"] = sum(row["validation"] == "valid" for row in report["records"])
    if report["records"]:
        report["median_trial_seconds"] = median(row["wall_seconds"] for row in report["records"])
    write_artifact(args.output, report)
    print(f"{report['valid_count']}/{len(report['records'])} valid | {report['elapsed_seconds']:.2f}s")
    return 0 if report["records"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
