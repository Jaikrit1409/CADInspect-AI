"""Prepare local visual evidence and run a bounded Ollama pilot."""

import argparse
from collections import Counter
from dataclasses import asdict, fields
from io import BytesIO
import json
from pathlib import Path
import re
from statistics import median
import sys

from PIL import Image, ImageDraw

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.ai_inputs import BACKGROUND, fit_native, prepare_inputs
from cadinspect.ai_inspection import eligibility, infer_component
from cadinspect.config import read_json, require_fields, resolve_input
from cadinspect.dataset import Dataset
from cadinspect.image_io import write_artifact
from cadinspect.ollama_client import InferenceSettings, OllamaClient, OllamaError


def stable_id(photo, stencil):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", photo) or not 1 <= stencil <= 255:
        raise ValueError("Invalid photo or stencil identifier")
    return f"{photo}--{stencil:03d}"


def load_index(dataset, cv_dir, assembly_filter=None, photo_filter=None):
    indexed = {}
    for sample in dataset.manifest.assemblies:
        if assembly_filter and assembly_filter != sample.id:
            continue
        definitions = {part.stencil_value: part for part in dataset.load_components(sample)}
        photos = [(sample.id, sample.id)] + [(f"{sample.id}__{v.id}", v.id)
                 for v in dataset.manifest.variants if v.assembly_id == sample.id]
        for photo, alias in photos:
            if photo_filter and photo_filter not in (photo, alias):
                continue
            stable_id(photo, 1)
            folder = resolve_input(cv_dir, Path(photo))
            document = read_json(folder / "component_evidence.json")
            rows = document.get("components") if isinstance(document, dict) else None
            if not isinstance(rows, list):
                raise ValueError(f"Invalid CV index at {folder}")
            seen = set()
            for row in rows:
                value = row["stencil_value"]
                definition = definitions.get(value)
                if (type(value) is not int or value in seen or definition is None
                        or row["assembly_id"] != sample.id or row["photo_id"] != photo
                        or row["name"] != definition.name or row["node_id"] != definition.node_id):
                    raise ValueError(f"CV component identity mismatch at {folder}")
                seen.add(value)
                indexed[photo, value] = (sample, alias, folder, row)
            if seen != definitions.keys():
                raise ValueError(f"Incomplete CV component index at {folder}")
    return indexed


def selection_for(args, indexed):
    selected = {}
    for key, (sample, alias, folder, row) in indexed.items():
        photo, stencil = key
        if args.assembly and args.assembly != sample.id or args.photo and args.photo not in (photo, alias):
            continue
        if args.component and args.component != stencil:
            continue
        selected[key] = (sample, folder, row)
    if args.full:
        return [(key, row, {"reason": "Explicit full or filtered run", "layout": args.layout})
                for key, row in selected.items()]
    if args.photo or args.assembly or args.component:
        raise ValueError("For subsets, use --full with the desired photo or stencil filter")
    config = read_json(args.pilot_config)
    require_fields(config, ("version", "selection"))
    if config["version"] != 1 or not isinstance(config["selection"], list) or not 1 <= len(config["selection"]) <= 16:
        raise ValueError("Pilot configuration must index at most 16 entries")
    plan = []
    seen = set()
    for row in config["selection"]:
        require_fields(row, ("photo", "stencil", "reason", "layout"), ("crossover", "repeat", "detail", "without_overlay"))
        key = row["photo"], row["stencil"]
        if key in seen or key not in selected or eligibility(selected[key][2]):
            raise ValueError(f"Pilot entry {key!r} must be unique, indexed and assessable")
        seen.add(key)
        plan.append((key, selected[key], row))
    return plan


def _review_sheet(items):
    columns, cell_w, cell_h = 2, 524, 244
    sheet = Image.new("RGB", (columns*cell_w, max(1, (len(items)+1)//2)*cell_h), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    for index, (label, comparison) in enumerate(items):
        x, y = index % columns*cell_w, index//columns*cell_h
        draw.text((x+10, y+8), label[:78], fill="white")
        draw.text((x+10, y+23), "CAD left | Photo right", fill="#ccd5e2")
        with Image.open(BytesIO(comparison)) as source:
            pic = fit_native(source.crop((0, 25, source.width, source.height)), 510)
            pic.thumbnail((510, 200))
            sheet.paste(pic, (x+(cell_w-pic.width)//2, y+39))
    return sheet


def _trial_plan(item, size):
    yield "primary", item["layout"], size, True
    if item.get("crossover"):
        yield "crossover", "side_by_side" if item["layout"] == "separate" else "separate", size, True
    if item.get("without_overlay"):
        yield "no_target_outline", item["layout"], size, False
    if item.get("detail"):
        yield "detail", item["layout"], max(size, 768), True
    if item.get("repeat"):
        yield "repeat", item["layout"], size, True



def summarize_pairs(records):
    primary = {row["component_id"]: row for row in records if row["trial"] == "primary"}
    pairs = []
    for other in records:
        if other["trial"] == "primary" or other["component_id"] not in primary:
            continue
        first = primary[other["component_id"]]
        left, right = first["observation"], other["observation"]
        pairs.append({
            "component_id": other["component_id"], "control": other["trial"],
            "primary_outcome": first["outcome"], "control_outcome": other["outcome"],
            "same_prepared_bytes": (first["input"]["sha256"] == other["input"]["sha256"]
                                    if "input" in first and "input" in other else None),
            "status_agrees": left["status"] == right["status"] if left and right else None,
            "observation_agrees": left == right if left and right else None,
        })
    return pairs

def run(args, client, dataset, settings, root):
    cv_dir = args.cv_dir.resolve()
    indexed = load_index(dataset, cv_dir, args.assembly, args.photo)
    plan = selection_for(args, indexed)
    if not plan:
        raise ValueError("No matching component entries")
    prompt = read_json(args.prompt_config)
    require_fields(prompt, ("version", "instructions"))
    if not all(isinstance(prompt[field], str) and prompt[field].strip() for field in ("version", "instructions")):
        raise ValueError("Prompt configuration fields must be nonempty strings")
    root.mkdir(parents=True, exist_ok=True)
    photo_specs = []
    for (photo, stencil), (_, _, row), item in plan:
        photo_specs.append({"component_id": stable_id(photo, stencil), "photo_id": photo,
                            "stencil_value": stencil, "name": row["name"],
                            "criteria": item["reason"], "cad_area_px": row["cad_area_px"],
                            "cad_region_count": row["region_count"],
                            "alpha_invalid_px": row.get("alpha_invalid_px"),
                            "trials": [dict(zip(("trial", "layout", "max_side", "target_overlay"), trial))
                                       for trial in _trial_plan(item, args.max_side)]})
    if args.pilot:
        write_artifact(root / "pilot_selection.json", {"prompt_version": prompt["version"], "entries": photo_specs})
        annotation = root / "annotation_template.json"
        if not annotation.exists():
            write_artifact(annotation, {"instructions": "Review the native CAD and photo crops and the original photographs if needed. Assign PRESENT or ABSENT only with independent physical evidence. Use UNCERTAIN for occlusion, poor visibility or ambiguous alignment. Leave unchecked labels null and record verification source and notes. Do not use model predictions as labels.",
                "entries": [{"component_id": item["component_id"], "physical_label": None,
                             "reviewer": None, "verification_source": None, "notes": None} for item in photo_specs]})

    prepared_items = []
    contact = []
    stencils = {}
    records = []

    def prepare(spec, entry):
        sample, folder, row = entry
        identifier = spec["component_id"]
        excluded = eligibility(row)
        if excluded:
            return [(spec, "primary", None, excluded)]
        if sample.id not in stencils:
            stencils[sample.id] = dataset.load_sample_image(sample, "mask")[0]
        items = []
        for trial in spec["trials"]:
            name = trial["trial"]
            prepared = prepare_inputs(folder, row, stencils[sample.id], layout=trial["layout"],
                                      max_side=trial["max_side"], target_overlay=trial["target_overlay"])
            target = resolve_input(root, Path("prepared") / f"{identifier}__{name}.png")
            target.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(BytesIO(prepared.comparison)) as preview:
                write_artifact(target, preview)
            for idx, data in enumerate(prepared.images):
                path = resolve_input(root, Path("prepared") / f"{identifier}__{name}__input{idx+1}.png")
                path.write_bytes(data)
            if args.pilot and name == "primary":
                contact.append((f"{identifier} {row['name']}", prepared.comparison))
            items.append((spec, name, prepared, None))
        return items

    if args.pilot or args.prepare_only:
        for spec, (_, entry, _) in zip(photo_specs, plan, strict=True):
            prepared_items.extend(prepare(spec, entry))
        if args.pilot:
            write_artifact(root / "pilot_contact_sheet.png", _review_sheet(contact))

    model = None
    unavailable = None
    if not args.prepare_only and any(eligibility(entry[2]) is None for _, entry, _ in plan):
        try:
            model = client.verify_model(args.model)
        except OllamaError as error:
            unavailable = {"code": error.code, "detail": str(error)}
    cache = None if args.no_cache else resolve_input(root, Path("cache"))
    evidence_dir = resolve_input(root, Path("evidence"))
    evidence_dir.mkdir(parents=True, exist_ok=True)
    items = prepared_items if args.pilot or args.prepare_only else (
        prepared for spec, (_, entry, _) in zip(photo_specs, plan, strict=True)
        for prepared in prepare(spec, entry))
    for spec, trial, prepared, excluded in items:
        identifier, name = spec["component_id"], spec["name"]
        row = {"component_id": identifier, "name": name, "trial": trial}
        if excluded:
            row.update(outcome="NOT_ASSESSABLE", observation=None, reason=excluded[1])
        elif args.prepare_only:
            row.update(outcome="PREPARED", observation=None)
        elif unavailable:
            row.update(outcome="FAILED", observation=None, failure=unavailable)
        else:
            row.update(infer_component(client, model, prepared, identifier, name, prompt, settings, cache,
                                       resume=not args.no_resume, retries=args.retries, repeat=trial == "repeat"))
            if row["attempts"][-1]["code"] in ("timeout", "unavailable"):
                unavailable = {"code": "remaining_requests_withheld", "detail": row["attempts"][-1]["detail"]}
        if prepared is not None:
            row["input"] = {field.name: getattr(prepared, field.name) for field in fields(prepared)
                            if field.name not in ("images", "comparison")}
        write_artifact(evidence_dir / f"{identifier}__{trial}.json", row)
        records.append(row)
        print(f"{identifier} {trial}: {row['outcome']} "
              f"{row.get('current_wall_seconds', 0):.2f}s", flush=True)

    runtime = None
    if model is not None and not unavailable:
        try:
            runtime = client.running_models()
        except OllamaError:
            pass
    statuses = Counter(r["outcome"] for r in records)
    measurements = [r["wall_seconds"] for r in records if r.get("wall_seconds") is not None and not r.get("cached")]
    live = [r for r in records if r.get("attempts") and not r.get("cached")]
    initial_valid = sum(r["attempts"][0]["code"] == "valid" for r in live)
    retries = sum(len(r["attempts"])-1 for r in live)
    groups = {}
    for r in records:
        if "input" in r:
            key = r["input"]["layout"]
            groups.setdefault(key, Counter())[r["outcome"]] += 1
    metrics = {
        "outcomes": dict(statuses), "layout_outcomes": groups, "live_trials": len(live),
        "first_attempt_valid": initial_valid, "retry_requests": retries,
        "wall_seconds": {"median": median(measurements), "min": min(measurements), "max": max(measurements),
                         "sum": sum(measurements)} if measurements else None,
        "model": asdict(model) if model is not None else None, "runtime": runtime,
        "cached_trials": sum(row.get("cached", False) for row in records), "service_failure": unavailable,
        "paired_controls": summarize_pairs(records) if args.pilot else [],
    }
    write_artifact(root / ("pilot_results.json" if args.pilot else "inference_results.json"), {"results": records})
    write_artifact(root / "inference_metrics.json", metrics)
    return 0 if statuses.get("VALID") or args.prepare_only or not statuses.get("FAILED") else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--full", action="store_true", help="Explicitly run the complete or filtered index")
    parser.add_argument("--manifest", type=Path, default=Path("configs/dataset_manifest.json"))
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--cv-dir", type=Path, default=Path("outputs/inspection_cv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/inspection_ai"))
    parser.add_argument("--assembly")
    parser.add_argument("--photo")
    parser.add_argument("--component", type=int)
    parser.add_argument("--endpoint", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen3-vl:2b-instruct")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--layout", choices=("separate", "side_by_side"), default="separate")
    parser.add_argument("--prompt-config", type=Path, default=Path("configs/ai_prompt.json"))
    parser.add_argument("--pilot-config", type=Path, default=Path("configs/ai_pilot.json"))
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--retries", type=int, choices=(0, 1, 2), default=1)
    args = parser.parse_args(argv)
    try:
        client = OllamaClient(args.endpoint, args.timeout)
        if args.check:
            print(json.dumps(asdict(client.verify_model(args.model)), indent=2))
            return 0
        if args.max_side < 32:
            raise ValueError("Input maximum side must be at least 32")
        settings = InferenceSettings(args.temperature, args.num_ctx, args.num_predict, args.seed)
        dataset = Dataset.from_manifest(args.manifest, args.dataset_root)
        root = args.output_dir.resolve()
        if (root.is_relative_to(dataset.manifest.root) or root.is_relative_to(Path("data/raw").resolve())
                or root == args.cv_dir.resolve() or root.is_relative_to(args.cv_dir.resolve())):
            raise ValueError("AI output must be outside raw data and CV evidence directories")
        return run(args, client, dataset, settings, root)
    except (OllamaError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"AI inspection unavailable: {error}", file=sys.stderr)
        return 2 if isinstance(error, OllamaError) else 1


if __name__ == "__main__":
    raise SystemExit(main())
