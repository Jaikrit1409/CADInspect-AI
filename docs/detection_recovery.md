# Step 7A detection recovery checkpoint

The subsequent approved CPU pilot and resume verification are documented in [the DINOv2 evaluation report](dinov2_pilot_evaluation.md).

The Step 6 baseline is `b411bb407167dcb30004fd3bf3ecbe6ea14287cf`. The staged preflight passed with 11 approved files. Line endings and EOF whitespace were normalized before staging, with identical Python syntax trees verified. The working tree was clean after that commit. The existing suite passed 118 tests in 15.30 s. The core environment remains separate from optional model dependencies.

## Independent review and real-to-real evidence

The review package is `outputs/step7a/independent_review/`. Start with `contact_sheet.png`, then open the individual board and native evidence via `review_index.json`. The set comprises the original 14 Step 6 pilot selections and six additional neighboring or counterpart components. It spans both assemblies and all three variants, with large enclosure panels, tiny hardware, fragmented regions, and a test case with 304 invalid-alpha target pixels.

Each board shows the full CAD and photo views, target stencil and approximate real location, and enlarged native crop displays. Variant boards also include the paired primary crop. The original PNGs, native crop pairs, binary masks and validity masks are available as separate files. Nearest-neighbor display enlargement aids review of tiny crops and adds no source detail. The package has no CV or model predictions. The 20-row `annotation_template.json` starts blank and accepts `PRESENT`, `ABSENT`, `UNCERTAIN` and `NOT_ASSESSABLE`. Enter visible evidence, occlusion, annotation notes, reviewer and verification source. Use UNCERTAIN if the component identity or mounting location is ambiguous. The primary photo is an appearance reference with unknown physical part state.

`outputs/step7a/real_reference_evidence.json` recomputes photo alignment and reports six comparisons over the three variants. All retained zero shift with 15, 15 and 16 agreeing textured patches respectively. Statistics use the expected stencil and shared valid-alpha support. Gradient correlation excludes a one-pixel border around invalid alpha.

| Variant and stencil | Gradient correlation | Changed fraction | Edge-change pixels | Invalid target pixels |
| --- | ---: | ---: | ---: | ---: |
| TestImage 024 | -0.003 | 58.97% | 2,588 | 0 |
| TestImage 010 | 0.028 | 33.01% | 1,397 | 0 |
| TestImage2 024 | -0.031 | 47.66% | 4,093 | 0 |
| TestImage2 002 | 0.965 | 0.34% | 2,718 | 304 |
| TestImage3 025 | -0.003 | 24.13% | 3,282 | 0 |
| TestImage3 007 | 0.915 | 2.35% | 598 | 0 |

The upper hardware neighborhoods have substantial localized appearance differences. The enclosure and washer examples also show how high masked similarity can coexist with localized changes or invalid pixels. To use a primary photo as a positive reference, review that physical component and the mounting location independently first. Compare other parts or occlusion against the reviewed mounting context. Keep changes and unchanged appearance as descriptive evidence until the reference state is known.

## Compact Qwen diagnostic

Ollama 0.40.21 reused the installed Qwen3-VL model. The documented `think: false` option was sent on all six requests. No response returned thinking text. Settings were temperature 0, context 4096 and a 96-token output cap. The prompt requested exactly `status`, `evidence` and `limitation`, with an 88-character string cap. The three variants ran first. Each case got one request and no retries. [Ollama Generate API](https://docs.ollama.com/api/generate)

| Case | Status | Limitation | Prompt / generated tokens | Wall s | Completion |
| --- | --- | --- | ---: | ---: | --- |
| TestImage 024 | UNCERTAIN | ambiguity | 1127 / 53 | 9.84 | stop |
| TestImage2 002 | UNCERTAIN | none | 1116 / 48 | 4.05 | stop |
| TestImage3 025 | UNCERTAIN | none | 1117 / 49 | 4.19 | stop |
| TestCase2 031 | UNCERTAIN | none | 1118 / 48 | 4.09 | stop |
| AI_sample_CAD 002 | UNCERTAIN | none | 1116 / 49 | 4.28 | stop |
| AI_sample_CAD 028 | UNCERTAIN | ambiguity | 1150 / 58 | 4.32 | stop |

All six parsed and the diagnostic took 37.02 seconds, with a 4.24 s median request. The shorter schema improved structured completion on a different, smaller set, so this is a descriptive comparison with the Step 6 pilot. Recognition stayed unsupported. Evidence phrases ended abruptly and often described cyan markers. TestImage 024 claimed a hex nut in the photo search crop even though the highlighted mounting area showed a flat gray region without a clearly visible hex head. TestCase2 031 mentioned a circular area, an observable cue in the crop, but supplied no verified part state. Qwen remains experimental. Further optimization and full inference are outside this assignment checkpoint.

## DINOv2 feasibility and download approval

Windows AMD64 Python 3.13.0 works with the installed user-level PyTorch 2.14.0+cpu. A local import reported CUDA unavailable. The core virtual environment does not have PyTorch. Common Torch Hub and Hugging Face cache directories and the workspace were checked, and no compatible local DINOv2 weights were found. The RTX 3050 Laptop GPU has 4,096 MiB VRAM, driver 576.83 and a driver-reported CUDA version of 12.9. The driver meets NVIDIA's published Windows minimum for CUDA 12.8. PyTorch publishes a CPython 3.13 Windows AMD64 CUDA 12.8 wheel for 2.10.0. That would be a separate, gigabyte-scale option, with device memory to benchmark separately. It is outside the proposed installation. Free space measured 16,387,702,784 bytes on C: and 81,329,848,320 bytes on D:. [PyTorch CPU package index](https://download.pytorch.org/whl/cpu/torch/) ? [PyTorch CUDA 12.8 package index](https://download.pytorch.org/whl/cu128/torch/) ? [NVIDIA CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)

The recommended pilot uses the already installed CPU PyTorch in an optional environment and downloads only Meta's pinned source and official 21 M-parameter ViT-S/14 checkpoint. Estimate **about 88?89 MB for weights plus a shallow source fetch**. Reserve **about 110 MB for downloads** as a planning estimate. HEAD and metadata requests from the local shell did not yield byte sizes. Verify transfer sizes and record the checkpoint digest before loading. The code and official weights use Apache-2.0. Keep the license and any applicable notices if redistributing artifacts, and avoid tracking weights in Git. [Meta DINOv2 model card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md) ? [Meta DINOv2 checkpoint links](https://github.com/facebookresearch/dinov2#pretrained-models) ? [Apache-2.0 license](https://github.com/facebookresearch/dinov2/blob/main/LICENSE)

Proposed commands, pending approval. No source, weight, or dependency download was made.

```powershell
$revision = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
New-Item -ItemType Directory -Force models | Out-Null
python -m venv --without-pip --system-site-packages models/dinov2-env
.\models\dinov2-env\Scripts\python.exe -c "import torch, numpy, PIL; print(torch.__version__, torch.cuda.is_available())"
git init models/dinov2-source
git -C models/dinov2-source fetch --depth 1 https://github.com/facebookresearch/dinov2.git $revision
git -C models/dinov2-source checkout --detach FETCH_HEAD
git -C models/dinov2-source rev-parse HEAD
git -C models/dinov2-source status --porcelain
curl.exe --fail --location --output models/dinov2_vits14_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
Get-FileHash -Algorithm SHA256 models/dinov2_vits14_pretrain.pth
```

There is no PyTorch package download on the proposed CPU route. The deep module expects the reviewed source revision and a separately recorded expected SHA-256. The digest check binds subsequent runs to the approved local artifact. It does not substitute for authenticated upstream provenance. [Pinned Meta revision](https://github.com/facebookresearch/dinov2/commit/7764ea0f912e53c92e82eb78a2a1631e92725fc8)

## Optional feature design and evaluation plan

`cadinspect/deep_features.py` is a checkpoint prototype. It loads a clean, pinned local checkout and digest-matched checkpoint, lazily imports PyTorch, uses inference mode and caches reference embeddings by revision, artifact hash, preprocessing, pixels and validity. It preserves aspect ratio and avoids upscaling. Inputs are padded to a 14-pixel patch lattice. Invalid alpha is masked and unreliable patches are omitted. The module exposes normalized global CLS and masked pooled patch vectors, cosine similarity, and a bounded spatial translation score with competing-peak ambiguity. Synthetic tests exercise the geometry and scoring. Live DINOv2 extraction and performance are pending the approved checkpoint download.

The proposed experiment compares global crop embeddings, masked pooled vectors and bounded spatial matches. Encode a contextual search patch grid once, place the reference stencil on a shared physical scale, and search within the displacement range supported by Step 5. Compare the best and separated runner-up alignments. Mask edges, neighboring hardware and background can still influence tokens, so sparse, fragmented, low-alpha and sub-patch components should retain uncertainty. Use the same verified photo-to-photo geometry to compare DINO patch and global similarities across the six selected regions. A cosine score is an appearance measure.

Freeze the review rubric and record independent labels before a scored evaluation. Keep the near-identical variants of each component in one split, and keep thresholds on distinct development examples where possible. With enough reviewed data, compare CV, compact Qwen, raw DINOv2 similarity and real-to-real evidence on definitive decision coverage, uncertainty and correct or incorrect definitive decisions. Use confusion matrices only with sufficient reviewed labels. Two assemblies cannot establish generalization. The measured registration error of 10?13 px is still material relative to small hardware.

After the source and weight download is approved and independent labels include visible present and verified absent examples, budget roughly 30?60 minutes for a small CPU smoke test and a first comparison report. This is a planning estimate. The data and checks have yet to establish whether either class can be demonstrated reliably.

## Reproduction and final checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q --basetemp .venv/step7a-preflight --tb=short
.\.venv\Scripts\python.exe scripts/compact_qwen_diagnostic.py
.\.venv\Scripts\python.exe scripts/prepare_independent_review.py
.\.venv\Scripts\python.exe -m pytest -q --basetemp .venv/step7a-tests --tb=short
.\.venv\Scripts\python.exe -m pip check
git diff --cached --check
git status --short --branch
git log -1 --oneline
git show --stat HEAD
git check-ignore -v outputs/step7a/compact_qwen.json models/dinov2-source/hubconf.py data/raw/AI_sample_CAD/BG_00.png
```

The review command reported 20 blinded cases and six verified zero-shift comparisons. The package was 82,342,532 bytes. The final test suite returned `126 passed in 16.47s` and the dependency check returned `No broken requirements found.` All 11 raw SHA-256 hashes match Step 1. Step 7A remains uncommitted with no remote configured.

```powershell
@'
from pathlib import Path
import json
root=Path("outputs/step7a/independent_review")
entries=json.loads((root/"review_index.json").read_text())["entries"]
template=json.loads((root/"annotation_template.json").read_text())
assert len(entries)==20 and len({r["component_id"] for r in entries})==20
assert {r["component_id"] for r in entries}=={r["component_id"] for r in template["entries"]}
assert all(all(value is None for key,value in row.items() if key!="component_id") for row in template["entries"])
assert all((root/r[key]).is_file() for r in entries for key in ("full_cad","full_real","board"))
assert all((root/name).is_file() for r in entries for name in r["native"].values())
assert not any("decision" in r or "prediction" in r or "match" in r for r in entries)
refs=json.loads((root.parent/"real_reference_evidence.json").read_text())["entries"]
assert len(refs)==6 and all(r["shift_xy"]==[0,0] for r in refs)
r=json.loads((root.parent/"compact_qwen.json").read_text())
assert len(r["records"])==6 and r["elapsed_seconds"]<600 and r["valid_count"]==6
print(f"Verified {len(entries)} blinded boards, {len(refs)} zero-shift comparisons and six compact trials")
print("Review package bytes:", sum(f.stat().st_size for f in root.rglob("*") if f.is_file()))
from pathlib import Path
import hashlib,json
root=Path("data/raw")
expected=json.loads(Path("reports/dataset_inventory.json").read_text())["files"]
actual={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
assert actual=={n:r["sha256"] for n,r in expected.items()}
print(f"{len(actual)} raw SHA-256 hashes match Step 1")
'@ | .\.venv\Scripts\python.exe -
```
