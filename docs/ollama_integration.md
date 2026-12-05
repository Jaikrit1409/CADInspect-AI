# Optional local multimodal inspection

Step 6 adds a separate, optional source of model observations for CAD component inspection. The existing classical CV pipeline runs without Ollama. AI records describe model outputs and failures. Physical annotations live in a separate reviewer template. Evidence fusion is a later step.

## Local setup and commands

Start a local Ollama instance with the already installed `qwen3-vl:2b-instruct` model, then verify it. The pilot uses Python's standard-library HTTP client and the project's existing image libraries. No Python AI framework is required. The endpoint is limited to a plain HTTP loopback address. Proxying and HTTP redirects are disabled.

```powershell
.\.venv\Scripts\python.exe scripts/inspect_components_ai.py --check
.\.venv\Scripts\python.exe scripts/inspect_components_ai.py --pilot --prepare-only
.\.venv\Scripts\python.exe scripts/inspect_components_ai.py --pilot
```

The availability check reads `/api/version`, `/api/tags` and `/api/show`. It requires an installed digest and an advertised vision capability before any image inference. Generation calls `/api/generate` with the JSON schema, ordered base64 PNGs, `stream: false` and `think: false`. The pilot uses temperature 0, context 4096, seed 42, a 256-token generation limit, 120 seconds per request and one request at a time. The running-model endpoint supplies engine-reported context size and VRAM. [Ollama generate API](https://docs.ollama.com/api/generate) ? [Ollama model information API](https://docs.ollama.com/api/show)

Use `--manifest`, `--dataset-root` and `--cv-dir` for alternate indexes. `--endpoint`, `--model`, `--timeout`, `--num-ctx`, `--num-predict`, `--prompt-config`, `--max-side` and `--output-dir` are configurable. The default artifact root is `outputs/inspection_ai/`. Exit code 2 indicates a service or model availability failure, or a run with zero valid responses. Individual inference failures are reported even when another trial succeeds.

The explicitly requested full-mode form is shown for future use. It was not executed during Step 6. The pilot findings below determine whether to approve it.

```powershell
.\.venv\Scripts\python.exe scripts/inspect_components_ai.py --full --layout separate --output-dir outputs/inspection_ai_full
```

Use `--photo`, `--assembly` or `--component` to limit that mode. It preserves zero-area entries as `NOT_ASSESSABLE` without sending model requests. The CV-only entry point remains `scripts/inspect_components.py`.

## Prepared images and schema

The native Step 5 PNGs remain authoritative. Inputs use the original CAD reference crop, the exact target stencil derived on its native grid, the expected photo box and surrounding native search crop. Cyan outlines mark target geometry only. Purple marks invalid photo pixels. An image is resized with its aspect ratio preserved and is never upscaled. Each panel has a 512 px maximum side in the baseline. Side-by-side layouts place the same panels on a labeled canvas. The detail controls permit up to 768 px per panel. Input byte hashes, source crop hashes, sizes, layout, marker settings and invalid-alpha fraction are retained.

The versioned prompt requests `PRESENT`, `ABSENT` or `UNCERTAIN`, along with visible evidence, expected and observed shape, occlusion, quality limitations, repeated-component ambiguity and a manual-review recommendation. The stable ID combines the manifest photo ID and stencil value. Local validation rejects the wrong ID, unknown status, missing or duplicate fields, invalid types and out-of-range confidence. Confidence is an optional uncalibrated self-report. AI inputs include component identity and geometry, while CV decisions and scores remain outside the prompt.

Valid observations are eligible for cache reuse only when the model digest, server revision, prompt and version, schema, prepared and native image hashes, component ID and inference settings match. `--no-cache` disables cache writes and reads. `--no-resume` reruns requests and refreshes valid cache entries. Explicit repeat trials bypass cached evidence. Failures remain in the per-trial JSON and are never reused as observations. Malformed or truncated JSON gets at most one retry under the default configuration. A timeout or unavailable service withholds remaining submissions and records their failure explicitly.

## Pilot plan and annotations

The 14 entries were chosen before sending any images. The plan covers both assemblies and all three variants, with examples of enclosure and panel structures, medium fasteners, two sub-25-pixel hardware stencils, highly fragmented components, repeated hardware with ambiguity, relative high and low CV scores, localized variant changes and the partially invalid stencil in TestImage2. A relatively strong CV score is a selection criterion and provides no physical label. The experiment starts with seven primary trials per layout and includes four paired layout crossovers, two no-marker controls, two 768-cap detail controls and two exact repeat trials.

Use `pilot_contact_sheet.png` and the untouched native crops to review the targets. In `annotation_template.json`, assign a physical label only after independent review. Use `UNCERTAIN` when visibility or alignment prevents a physical conclusion. Record the reviewer, verification source and notes. All labels start null. The variants share source pixels and cannot serve as independent evaluation examples.

## Measured pilot results

The local API returned Ollama 0.40.21 and model digest `afc393e3572c07db0bc84aa460d928a16c75f3fbb9ca9e0dccc4fbd2dafb573e`. The installed Qwen3-VL tag advertised completion, vision and tools, with Q4_K_M quantization and reported parameter size 1.7B. The live request path returned vision-conditioned schema responses. The model was reused locally throughout.

I stopped the pilot after **14 completed trials** because structured output kept truncating and three completed trials took more than 60 seconds. Nine planned trials were withheld and one had no finalized response at the checkpoint. The trial runner was stopped while the Ollama service stayed running. This completed coverage of eight distinct components across both assemblies. Every planned case, including the variant and alpha-overlap cases, has prepared inputs, but no variant received a completed prediction.

| Reliability measure | Result |
| --- | ---: |
| Valid trials after permitted retries | 5 / 14 (35.7%) |
| Valid on first attempt | 4 / 14 (28.6%) |
| Failed trials | 9 / 14 (64.3%) |
| Completed API attempts, including retries | 24 |
| API attempts truncated with `done_reason: length` | 19 / 24 |
| Separate-image trials with valid JSON | 2 / 7 |
| Side-by-side trials with valid JSON | 3 / 7 |
| Valid primary observations | 2 / 8 completed primary trials |
| Model statuses among valid responses | 5 UNCERTAIN, 0 PRESENT, 0 ABSENT |

The layout counts include completed controls and retries and have small, partly different groups. Among the two completed layout crossovers, the enclosure returned a valid side-by-side observation after its separate-image primary failed. The tiny hardware case was uncertain in both layouts with different descriptive evidence. Both completed no-marker controls failed, as did their marked counterparts. The completed 768-cap trial and its primary had byte-identical images because the native crops were already small. The second detail trial was withheld, so the run could not isolate the effect of resizing. The exact repeat of `TestCase2--031` failed twice on identical bytes in 93.27 and 82.14 seconds. The same-byte detail control repeated an uncertain status with a different structured observation.

### Per-component outcomes

The table reports the primary trial. A failed or withheld trial carries no prediction. The enclosure's valid crossover was `UNCERTAIN`, independent of its failed primary.

| Component ID | Component name | Primary trial |
| --- | --- | --- |
| AI_sample_CAD--002 | box | FAILED |
| AI_sample_CAD--001 | side_cover | FAILED |
| AI_sample_CAD--010 | large_washer_1 | FAILED |
| AI_sample_CAD--027 | hex nut style 1 gradeab_iso-7_BRep_1.003 | UNCERTAIN |
| AI_sample_CAD--028 | hex nut style 1 gradeab_iso-7_BRep_1.004 | UNCERTAIN |
| TestCase2--002 | Side cover-1 | FAILED |
| TestCase2--029 | Bolts_M8_3 | FAILED |
| TestCase2--031 | Bolts_M8_1 | FAILED |
| TestCase2--011 | Nuts_M10_4 | UNFINALIZED |
| AI_sample_CAD__TestImage--024 | hex nut style 1 gradeab_iso-7_BRep_1.021 | WITHHELD |
| AI_sample_CAD__TestImage2--024 | hex nut style 1 gradeab_iso-7_BRep_1.021 | WITHHELD |
| AI_sample_CAD__TestImage2--002 | box | WITHHELD |
| AI_sample_CAD__TestImage3--025 | hex nut style 1 gradeab_iso-7_BRep_1.017 | WITHHELD |
| AI_sample_CAD__TestImage3--007 | large_washer_4 | WITHHELD |

The enclosure crossover mentioned the box, bolts and reflections, features that can be seen in the review pair. For `AI_sample_CAD--027`, the model reported a partially visible hex nut, although the photo search crop shows a narrow, poorly resolved edge and background. The claimed shape could not be verified. For `AI_sample_CAD--028`, responses claimed invalid photo pixels even though the native validity mask was fully valid. Some observations repeated the prompt or component name as evidence. All five valid observations were uncertain and gave `manual_review: false`. These checks separate grammatical validity, useful observations and unsupported claims. No independently reviewed physical labels were available for accuracy measurement.

### Latency and memory

| Measurement | Result |
| --- | ---: |
| Completed trial wall time, median | 15.31 s |
| Completed trial wall time, mean | 28.27 s |
| Completed trial wall time, minimum / maximum | 6.82 / 93.27 s |
| Sum of completed trial times | 395.84 s |
| Runner wall time to checkpoint, including preparation and unfinished work | 516.03 s |
| Whole RTX 3050 GPU VRAM peak, sampled by NVIDIA-SMI | 2,786 MiB out of 4,096 MiB |
| Ollama resident model `size_vram` / context | 1,863,361,494 bytes / 4096 |

The 482 whole-GPU samples include memory from other processes if present. On these partial measurements, 138 eligible pairs would take about **35 minutes at the median** or **65 minutes at the observed mean** for one configuration with the same retry policy. This extrapolation separates timing from prediction reliability. Full-dataset inference was withheld.

## Verification and checkpoint reproduction

The Step 5 baseline is `39a71330844fd1a3d350044ef2eb16a5ab39a8a1`. Staged verification found one extra EOF blank line each in `cadinspect/features.py` and `cadinspect/inspection_regions.py`. I removed those two blank lines, verified identical Python ASTs, and restaged the files. The final staged check passed with twelve approved files and the tree was clean after the local commit.

```powershell
git diff --cached --check
git diff --cached --stat
git diff --cached --name-only
git status --short --branch
git log -1 --oneline
git show --stat HEAD
.\.venv\Scripts\python.exe -m pytest -q --basetemp .venv/step6-preflight --tb=short
.\.venv\Scripts\python.exe -m pytest -q --basetemp .venv/step6-complete-tests --tb=short
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/inspect_components_ai.py --check
git check-ignore -v outputs/inspection_ai/pilot_results.json data/raw/AI_sample_CAD/BG_00.png .venv/Scripts/python.exe .pytest_cache/v/cache/nodeids model.gguf
git diff --cached --name-only
git remote -v
```

The preflight suite returned `91 passed in 12.85s`. The final suite returned `118 passed in 24.75s`, including 27 new tests. The tests cover mock request construction, local capability checks, errors and timeouts, image preparation, schema errors, cache resume and invalidation, zero-area exclusion, and CLI success and fallback. `pip check` returned `No broken requirements found.` All Step 6 work remains unstaged and uncommitted.

The measured run used the command below. Because the checkpoint terminated the runner, its Windows exit code was 4294967295. Resume controls apply to normal cached runs. The measured pilot disabled caching to count independent requests.

```powershell
@'
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep

start = perf_counter()
run = subprocess.Popen([sys.executable, "scripts/inspect_components_ai.py", "--pilot", "--no-cache"])
samples = []
while run.poll() is None:
    try:
        reading = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=3).splitlines()
        samples.append(int(reading[0]))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    sleep(1)
path = Path("outputs/inspection_ai/gpu_measurement.json")
path.parent.mkdir(parents=True, exist_ok=True)
data = {"whole_gpu_peak_mib": max(samples) if samples else None,
        "initial_sample_mib": samples[0] if samples else None,
        "sample_count": len(samples), "process_seconds": perf_counter()-start,
        "exit_code": run.returncode}
path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
print(data)
raise SystemExit(run.returncode)
'@ | .\.venv\Scripts\python.exe -
```

At the checkpoint I matched the pilot command line and stopped only the two Python entries in its Windows process tree. I left the local service and model installation intact. The following aggregation preserved completed records and materialized explicit missing-trial outcomes without further model calls.

```powershell
@'
from collections import Counter
from dataclasses import asdict, fields
import hashlib
import json
from pathlib import Path
from statistics import median

from cadinspect.ai_inputs import prepare_inputs
from cadinspect.dataset import Dataset
from cadinspect.image_io import write_artifact
from cadinspect.ollama_client import OllamaClient
from scripts.inspect_components_ai import load_index, summarize_pairs

root = Path("outputs/inspection_ai").resolve()
plan = json.loads((root/"pilot_selection.json").read_text(encoding="utf-8"))["entries"]
dataset = Dataset.from_manifest(Path("configs/dataset_manifest.json"))
index = load_index(dataset, Path("outputs/inspection_cv").resolve())
stop = "Pilot stopped after recurring truncated JSON and repeated trial times above 60 seconds."
stencils = {}
records = []
unfinalized = 0
for spec in plan:
    identifier = spec["component_id"]
    for trial in spec["trials"]:
        trial_name = trial["trial"]
        prefix = f"{identifier}__{trial_name}"
        path = root/"evidence"/f"{prefix}.json"
        if path.is_file():
            records.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        sample, _, directory, row = index[spec["photo_id"], spec["stencil_value"]]
        if sample.id not in stencils:
            stencils[sample.id] = dataset.load_sample_image(sample, "mask")[0]
        prepared = prepare_inputs(directory, row, stencils[sample.id], layout=trial["layout"],
                                  max_side=trial["max_side"], target_overlay=trial["target_overlay"])
        for i, expected in enumerate(prepared.sha256, 1):
            assert hashlib.sha256((root/"prepared"/f"{prefix}__input{i}.png").read_bytes()).hexdigest() == expected
        unfinalized += 1
        record = {"component_id": identifier, "name": spec["name"], "trial": trial_name,
                  "outcome": "UNFINALIZED" if unfinalized == 1 else "WITHHELD",
                  "observation": None,
                  "failure": {"code": "pilot_checkpoint",
                              "detail": stop if unfinalized > 1 else stop + " No completed record for this trial."},
                  "input": {field.name: getattr(prepared, field.name) for field in fields(prepared)
                            if field.name not in ("images", "comparison")}}
        write_artifact(path, record)
        records.append(record)

live = [row for row in records if row.get("attempts") and not row.get("cached")]
measurements = [row["wall_seconds"] for row in live]
attempts = [a for row in live for a in row["attempts"]]
statuses = Counter(row["outcome"] for row in records)
layouts = {}
for record in records:
    layouts.setdefault(record["input"]["layout"], Counter())[record["outcome"]] += 1
client = OllamaClient()
metrics = {
    "outcomes": dict(statuses), "layout_outcomes": layouts, "live_trials": len(live),
    "first_attempt_valid": sum(row["attempts"][0]["code"] == "valid" for row in live),
    "retry_requests": sum(len(row["attempts"])-1 for row in live),
    "completed_api_attempts": len(attempts),
    "completed_api_attempt_outcomes": Counter(a["code"] for a in attempts),
    "wall_seconds": {"median": median(measurements), "min": min(measurements),
                     "max": max(measurements), "sum": sum(measurements)},
    "model": asdict(client.verify_model("qwen3-vl:2b-instruct")),
    "runtime": client.running_models(), "cached_trials": 0, "service_failure": None,
    "paired_controls": summarize_pairs(records),
    "pilot_checkpoint": stop,
    "gpu_measurement": json.loads((root/"gpu_measurement.json").read_text(encoding="utf-8")),
}
write_artifact(root/"pilot_results.json", {"results": records})
write_artifact(root/"inference_metrics.json", metrics)
print(json.dumps(metrics, indent=2))
'@ | .\.venv\Scripts\python.exe -
```

The independent export verification used the following command.

```powershell
@'
import hashlib
import json
from pathlib import Path

root = Path("outputs/inspection_ai")
selection = json.loads((root/"pilot_selection.json").read_text())["entries"]
rows = json.loads((root/"pilot_results.json").read_text())["results"]
labels = json.loads((root/"annotation_template.json").read_text())["entries"]
planned = {(item["component_id"], trial["trial"])
           for item in selection for trial in item["trials"]}
assert len(selection) == 14 and len(planned) == 24
assert {(row["component_id"], row["trial"]) for row in rows} == planned
assert len(rows) == 24 and all(row["physical_label"] is None for row in labels)
metrics = json.loads((root/"inference_metrics.json").read_text())
for row in rows:
    prefix = f"{row['component_id']}__{row['trial']}"
    d = json.loads((root/"evidence"/f"{prefix}.json").read_text())
    assert d == row
    for i, expected in enumerate(row["input"]["sha256"], start=1):
        actual = hashlib.sha256((root/"prepared"/f"{prefix}__input{i}.png").read_bytes()).hexdigest()
        assert actual == expected, prefix
    cv_root = Path("outputs/inspection_cv")/row["component_id"].rsplit("--", 1)[0]
    stencil = int(row["component_id"].rsplit("--", 1)[1])
    evidence = json.loads((cv_root/"component_evidence.json").read_text())["components"]
    source = next(item for item in evidence if item["stencil_value"] == stencil)
    assert source["cad_area_px"] > 0 and row["name"] == source["name"]
    for role, path in source["artifacts"].items():
        assert hashlib.sha256((cv_root/path).read_bytes()).hexdigest() == row["input"]["native_sha256"][role]
    if row["observation"]:
        assert row["observation"]["component_id"] == row["component_id"]
assert (root/"pilot_contact_sheet.png").is_file()
assert metrics["live_trials"] == 14 and metrics["cached_trials"] == 0
assert metrics["outcomes"] == {"FAILED": 9, "VALID": 5, "UNFINALIZED": 1, "WITHHELD": 9}
assert all(a["done_reason"] == "length" for row in rows for a in row.get("attempts", [])
           if a["code"] == "invalid_structured_response")
print("14 selected component IDs, 24 recorded trials, 14 blank human labels")
print("Prepared-image hashes, native-evidence hashes and per-trial records match")
from pathlib import Path
import hashlib,json
root=Path("data/raw")
expected=json.loads(Path("reports/dataset_inventory.json").read_text())["files"]
actual={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
assert actual=={n:r["sha256"] for n,r in expected.items()}
print(f"{len(actual)} raw SHA-256 hashes match Step 1")
'@ | .\.venv\Scripts\python.exe -
```

The verification exited 0 and reported 14 selected IDs, 24 recorded outcomes, 14 blank human labels, and matching image and evidence hashes. All 11 source dataset SHA-256 hashes still matched Step 1. The final Git index and remote listing were empty.

## Step 7 recommendation

Hold full-dataset inference. First evaluate a compact grammar with bounded descriptions on a small, interleaved pilot. Put the change-map cases early so an early stop still covers them. Require usable structured outputs with acceptable latency before evaluating recognition against independently reviewed physical labels. Preserve uncertainty and keep AI observations separate from CV evidence until calibration and error review justify a fusion rule.
