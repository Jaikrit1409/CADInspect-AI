# Classical CV inspection baseline

Step 5 compares CAD stencil locations with local photographic edge and gradient evidence. It exports provisional decisions, crop pairs and diagnostic data for all configured photographs. The supplied dataset contains no independently verified part-presence labels.

## Approximate registration

The pipeline reruns the Step 4 identity, manual, SIFT and ORB diagnostics. The manual, SIFT and ORB workflows still compare similarity, affine and homography with the Step 4 fitting criteria. Their attempts and original quality states remain visible in `inspection.json`. Step 5 adds a separate approximate-selection check.

Eligibility requires a plausible transform, at least three held-out landmarks, a held-out CAD convex hull covering at least 0.5% of the stencil support bounding rectangle, held-out RMSE at most 25 native pixels, and valid projected foreground coverage of at least 85%. Non-identity fits must still pass their Step 4 gates. The lowest held-out error wins, with the simpler transformation preferred within 1 px of the best. Identity can enter this selection with independent support while its original Step 4 attempt remains diagnostic. Its use authorizes geometric inspection regions only.

Held-out coverage below 15% is flagged as sparse. All five photos meet that flag. The first assembly's held-out tips lie on the rear slotted surface and have only 1.01% CAD hull coverage. TestCase2 has 8.20% coverage and uses the center plate and lower visible fasteners as checks. The existing points cannot independently fit and validate multiple surface-specific transforms, so no local homography was estimated. The three variants reuse the base landmarks only when every decoded 33 ? 33 landmark neighborhood agrees exactly. Shared pixels make the variants dependent cases.

## Native search regions and features

The projected stencil and each disconnected island stay intact. Boxes use native `[x0, y0, x1, y1]` with exclusive maxima and coordinates use `(x, y)`. Crop-relative photo points add the real context origin. A CAD point maps through the reported homography before subtracting the real crop origin. The inverse maps the opposite way. The original CAD crop has its own native origin. `component_evidence.json` records all of these coordinates.

The shift radius is the smaller of 32 px and 6 px plus the ceiling of 0.08 times the square root of projected area plus 1.5 times the held-out RMSE. The crop includes a further 8 px of context and clips to the image. This padding is a heuristic for searching a neighborhood. Local alignment uncertainty depends on the surface, landmark coverage and component scale. Only photo pixels passing the configured alpha threshold contribute.

Crops use grayscale, limited contrast equalization (CLAHE), mild Gaussian smoothing, Canny edges, and Sobel gradient magnitude and orientation. The matcher samples the stencil boundary nearest CAD edges and compares it with the photo edge-distance field. It also computes zero-mean normalized correlation of sampled gradient magnitudes and unsigned orientation agreement. A constant feature or insufficient valid anchors yields an unavailable score. The matcher uses neither raw RGB similarity nor an empirically unsupported scale search. Changes in scale and viewpoint remain a failure mode. [OpenCV image processing reference](https://docs.opencv.org/2.4.13.7/modules/imgproc/doc/miscellaneous_transformations.html)

The search evaluates integer translations on a four-pixel grid and refines the five strongest neighborhoods at one-pixel spacing. At most 320 anchors contribute per candidate. Restricting anchors to projected CAD boundaries reduces the influence of unrelated photo edges. An alternate at least 8 px from the best and within 0.045 score units marks ambiguity. Candidate box IoU of at least 0.60 between stencils also flags shared evidence. This conservative box comparison can flag overlapping boxes from disconnected regions. A stencil whose largest island has less than 12% of its area retains its search crop and all geometry, with matching marked insufficient for a single translation.

Wider search radii admit more candidate shifts and more repeated hardware responses. The coarse grid work grows approximately with the square of the radius. Larger padded crops also cost more to process and export. Feature computation uses native crops, while contact sheets and overlays use bounded display copies. The pipeline keeps source images for one photo case and processes component crops one at a time.

## Evidence and decision rules

The versioned configuration is `configs/inspection_cv.json`. Each evidence row includes CAD identity and visibility, registration quality, expected and search boxes, best and alternate candidates, integer displacement, coverage, overlap conflicts, optional variant change evidence, and the provisional status and reasons. Missing values are serialized as null. Scores are heuristic measurements.

- **NOT_ASSESSABLE** applies to zero-area CAD, unavailable supported projection or zero valid photo support. It does not establish a physical state.
- **UNCERTAIN** includes tiny references, poor valid coverage, ambiguous fits, insufficient stable boundaries or disagreement between structure and edges. The default assessment requires at least 100 CAD pixels and at least 95% valid clipped-adjusted expected support and candidate support. The square root of the dominant island area must exceed 3.5 times the held-out RMSE, with a further 1.5 multiplier under sparse coverage. This is a conservative scale check and does not convert global RMSE into a local error bound.
- **PRESENT** requires all eligibility gates and unique support meeting edge 0.76, gradient structure 0.48 and orientation 0.77.
- **ABSENT** requires all eligibility gates, weak component edge evidence, a verified local change and independent empty-reference evidence with provenance. Neither weak matching nor changed pixels can substitute for that evidence. The supplied dataset has no verified empty reference. The API supports that evidence type and the synthetic tests exercise the rule.

Green, red, amber and gray indicate provisional present, absent, uncertain and not assessable. A physical absence decision would color the expected region. Neutral cyan and slate show candidate and search geometry. Stencil colors in the expected region views identify geometry only.

## Real-to-real change evidence

Real-photo comparison is optional and separate from the CAD-to-real workflow. Before calculating a difference, the implementation uses phase correlation on a 4 ? 4 photo grid, requiring spatial consensus among textured patches and a bounded translation. The photographs retain their native pixel grids after the verification step. Valid alpha overlap excludes transparent pixels and the boundary around invalid pixels is excluded from edge comparisons. [OpenCV phase correlation reference](https://docs.opencv.org/3.4.20/d7/df3/group__imgproc__motion.html)

The comparison estimates broad gain and offset with robust quantiles, attenuates low-frequency local brightness bias, and combines normalized intensity and edge changes. Eight-connected regions smaller than 25 pixels are filtered. The per-component output measures change overlap on valid expected stencil pixels. A gain or offset without residual local changes can be compatible with lighting. Localized differences can reflect lighting, transparency, editing or physical changes, and the change map does not resolve the cause. The primary photo provides an appearance baseline with unknown part state. The inferred association is recorded with every variant result.

## Commands and artifacts

```powershell
.\.venv\Scripts\python.exe scripts/inspect_components.py --all --compare-variants
.\.venv\Scripts\python.exe scripts/inspect_components.py --photo TestImage2 --compare-variants --config configs/inspection_cv.json
.\.venv\Scripts\python.exe scripts/inspect_components.py --assembly TestCase2 --search-radius 24 --output-dir outputs/inspection_cv_radius24
```

Supply a manifest and dataset location with `--manifest` and `--dataset-root`. Change registration and decision settings through `--config`. Use `--landmarks-dir`, `--feature-max-side` and `--search-radius` for specific overrides. Use separate output directories to compare settings. Exit 0 means all selected photos had supported approximate alignment, 2 means at least one selected photo lacked alignment and still has a report, and 1 indicates an input or execution error.

Each `outputs/inspection_cv/<photo_id>/` contains `inspection.json`, `component_evidence.json`, provisional CAD and real overlays, expected regions and boxes, `local_matches.png`, the evidence contact sheet and edge comparisons. A variant comparison also exports `change_heatmap.png` and, when alignment permits, a binary `change_mask.png`. For every available projected crop, the export includes the unmodified native CAD crop, native real search image, valid-alpha mask at search size and the tight expected binary mask. The crop index provides origins, the registration matrix, candidate box, scores and validity for reproducible later inspection.

## Measured results

| Photo | Selected | Held-out RMSE, identity / homography | Definitions / assessable references | Present / absent / uncertain / not assessable | Matches / ambiguous / invalid regions | Median edge score / shift |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AI_sample_CAD | Identity | 10.44 / 15.47 px | 32 / 29 | 0 / 0 / 29 / 3 | 16 / 14 / 0 | 0.509 / 18.16 px |
| TestCase2 | Identity | 13.29 / 13.58 px | 32 / 22 | 0 / 0 / 22 / 10 | 16 / 14 / 0 | 0.599 / 15.66 px |
| TestImage | Identity | 10.44 / 15.47 px | 32 / 29 | 0 / 0 / 29 / 3 | 16 / 15 / 0 | 0.442 / 20.63 px |
| TestImage2 | Identity | 10.44 / 15.47 px | 32 / 29 | 0 / 0 / 29 / 3 | 16 / 15 / 1 | 0.509 / 21.77 px |
| TestImage3 | Identity | 10.44 / 15.47 px | 32 / 29 | 0 / 0 / 29 / 3 | 16 / 14 / 0 | 0.509 / 17.44 px |

Assessable reference count denotes visible CAD support with some valid projected photo pixels. Evidence sufficiency is a separate decision gate. Invalid region count records any alpha overlap, clipping, or missing projection for a visible CAD stencil. No reference fell below the configured expected valid-fraction gate. All 22 empty entries stayed not assessable.

The first assembly's manual similarity and affine held-out RMSE values were 15.19 and 19.88 px, and the same values applied to its variants. TestCase2's were 19.30 and 13.87 px. Neither fit passed the original inlier-count gate. The manual homographies retained their Step 4 acceptance and had larger held-out errors than identity. SIFT retained 2 pairs and ORB 1 on the first assembly and variants. TestCase2 retained 1 and 0. None of the automatic fits passed. Full attempt rows and timings are preserved in each report.

| Variant | Agreeing textured patches | Verified shift | Valid alpha overlap | Change regions | Changed pixels | Edge-change pixels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TestImage | 15 / 16 | (0, 0) px | 100% | 11 | 31,473 | 61,135 |
| TestImage2 | 15 / 16 | (0, 0) px | 99.9975% | 45 | 30,801 | 24,817 |
| TestImage3 | 16 / 16 | (0, 0) px | 100% | 34 | 8,219 | 3,924 |

Edge-change pixels and retained intensity or combined-change pixels are distinct diagnostics.

| Photo | Registration s | Projection/region s | Local features s | Search s | Photo comparison s | Classification s | Total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AI_sample_CAD | 2.886 | 1.446 | 0.734 | 0.511 | 0 | <0.001 | 14.109 |
| TestCase2 | 0.562 | 0.792 | 0.278 | 0.508 | 0 | <0.001 | 7.598 |
| TestImage | 0.835 | 1.322 | 0.679 | 0.497 | 0.644 | <0.001 | 12.791 |
| TestImage2 | 0.845 | 1.355 | 0.753 | 0.503 | 0.662 | <0.001 | 13.129 |
| TestImage3 | 0.779 | 1.321 | 0.705 | 0.512 | 0.655 | <0.001 | 12.821 |

Total time includes file decoding, crop export and diagnostic rendering through the evidence JSON. The final summary JSON write is excluded. Individual timings are one measured run.

### Interpretation

There were 80 local candidates from 35,279 candidate positions and 72 ambiguous component results. Fifty-eight visible rows had no dominant island supporting a reliable single translation. Seventy-six visible rows were flagged for registration uncertainty at their component scale. Reasons can overlap. Medians describe the candidates that the search returned. They give no calibrated certainty.

The three change heatmaps concentrated at the upper-right hardware position for TestImage and TestImage2, and at the upper-left hardware position for TestImage3. Stencil 24 had the largest overlap in the first two comparisons at 18,140 and 14,663 changed pixels. Stencil 25 had the largest overlap in the third at 7,599 pixels. TestImage2 had 304 invalid-alpha pixels in stencil 2. That region still met the aggregate validity gate. These measurements describe appearance in a shared pixel grid. The dataset supplies neither a verified empty reference nor independent physical labels, so no real-world accuracy metrics were calculated.

The 14 synthetic tests cover held-out model choice, padding and coordinate transforms, recovered local translation, repeated structures, insufficient edge signal, fragmented and tiny regions, alpha exclusion, real-to-real translation, unchanged and lighting-only cases, synthetic component removal, decision rules, and CLI success and failure. In the synthetic removal case local change alone stays uncertain. The absence branch requires independent empty-reference corroboration.

## Reproduction and verification

The committed Step 4 baseline is `610a0bee6392f4893c59afafd92144634cfa7a4b`. The corrected staged check passed with exactly 12 files, 1,815 insertions and 23 deletions. Git reported a clean tree immediately after the commit.

```powershell
git diff --cached --check
git diff --cached --stat
git diff --cached --name-only
.\.venv\Scripts\python.exe -m pytest -q --basetemp .venv/step5-preflight-corrected --tb=short
.\.venv\Scripts\python.exe -m pytest -q tests/test_inspection_cv.py --basetemp .venv/step5-new-tests --tb=short
.\.venv\Scripts\python.exe -m pytest -q --basetemp .venv/step5-final-tests --tb=short --durations=5
.\.venv\Scripts\python.exe -m pip check
git status --short --branch
git log -1 --oneline
git show --stat HEAD
git diff --check
git check-ignore -v outputs/inspection_cv/AI_sample_CAD/inspection.json outputs/inspection_cv/AI_sample_CAD__TestImage2/change_heatmap.png data/raw/AI_sample_CAD/BG_00.png .venv/Scripts/python.exe .pytest_cache/v/cache/nodeids
git ls-files outputs data/raw .venv reports
git diff --cached --name-only
git remote -v
```

The corrected preflight returned `77 passed in 12.35s`. The targeted test run returned `14 passed in 1.32s`. The final suite returned `91 passed in 13.00s`. The dependency check returned `No broken requirements found.` The final staged-file, tracked-input and remote checks were empty. Step 5 remains uncommitted.

### Measured invocation

The following command uses the same entry point as the standalone CLI and measures the Windows process-wide peak working set.

```powershell
@'
import ctypes
from ctypes import wintypes
from scripts.inspect_components import main

class Memory(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (key, ctypes.c_size_t) for key in (
            "peak", "working", "peak_paged", "paged", "peak_nonpaged", "nonpaged",
            "pagefile", "peak_pagefile",
        )
    ]

ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
query = ctypes.windll.psapi.GetProcessMemoryInfo
query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Memory), wintypes.DWORD)
query.restype = wintypes.BOOL
code = main(["--all", "--compare-variants"])
counters = Memory()
counters.size = ctypes.sizeof(counters)
if query(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.size):
    print(f"Process-wide peak working set: {counters.peak:,} bytes")
raise SystemExit(code)
'@ | .\.venv\Scripts\python.exe -
```

It exited 0 for the five-photo run. The sum of the reported case times was 60.448 s. The peak working set was 873,529,344 bytes and includes Python, OpenCV, the input images, and crop and change-map processing. The output tree contained 603 files totaling 212,344,962 bytes.

### Independent export and raw-data checks

```powershell
@'
from collections import Counter
from pathlib import Path
import hashlib
import json

import numpy as np
from PIL import Image

from cadinspect.dataset import Dataset
from cadinspect.registration import alpha_valid

root = Path("data/raw")
inventory = json.loads(Path("reports/dataset_inventory.json").read_text())["files"]
actual = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in root.rglob("*") if p.is_file()}
assert actual == {name: row["sha256"] for name, row in inventory.items()}
print(f"{len(actual)} raw SHA-256 hashes match Step 1")
dataset = Dataset.from_manifest(Path("configs/dataset_manifest.json"))
out = Path("outputs/inspection_cv")
totals, pair_count, maps = Counter(), 0, 0
for sample in dataset.manifest.assemblies:
    cad, _ = dataset.load_sample_image(sample, "cad")
    stencil, _ = dataset.load_sample_image(sample, "mask")
    variants = [None, *(v for v in dataset.manifest.variants if v.assembly_id == sample.id)]
    for variant in variants:
        identifier = sample.id if variant is None else f"{sample.id}__{variant.id}"
        folder = out / identifier
        report = json.loads((folder / "inspection.json").read_text())
        rows = json.loads((folder / "component_evidence.json").read_text())["components"]
        assert len(rows) == 32 and len(report["registration_attempts"]) == 10
        assert report["registration"]["model"] == "identity"
        assert not any(a["state"] == "ACCEPTED" for a in report["registration_attempts"]
                       if a["method"] in ("sift", "orb"))
        photo, _ = (dataset.load_variant_image(variant) if variant
                    else dataset.load_sample_image(sample, "real"))
        valid = alpha_valid(photo)
        if valid is None:
            valid = np.ones(photo.shape[:2], dtype=bool)
        counts = Counter(row["decision"]["status"] for row in rows)
        assert all(counts[key] == value for key, value in report["status_counts"].items())
        for row in rows:
            assert row["decision"]["reasons"]
            value = row["stencil_value"]
            original = stencil[:, :, 0] == value
            assert int(original.sum()) == row["cad_area_px"]
            files = row["artifacts"]
            if not row["cad_area_px"]:
                assert row["decision"]["status"] == "NOT_ASSESSABLE" and not files
                continue
            ex0, ey0, ex1, ey1 = row["expected_bbox"]
            x0, y0, x1, y1 = row["search_bbox"]
            cx, cy = row["cad_crop_origin_xy"]
            assert row["alpha_invalid_px"] == int(np.count_nonzero(original & ~valid))
            with Image.open(folder / files["expected_mask"]) as mask:
                assert mask.mode == "1" and np.array_equal(mask, original[ey0:ey1, ex0:ex1])
            with Image.open(folder / files["valid_alpha"]) as mask:
                assert mask.mode == "1" and np.array_equal(mask, valid[y0:y1, x0:x1])
            with Image.open(folder / files["cad_reference"]) as crop:
                assert np.array_equal(crop, cad[cy:cy+crop.height, cx:cx+crop.width])
            with Image.open(folder / files["real_context"]) as crop:
                assert np.array_equal(crop, photo[y0:y1, x0:x1])
            pair_count += 1
        if variant is not None:
            assert report["change_comparison"]["alignment"]["verified"]
            assert (folder / "change_heatmap.png").is_file()
            with Image.open(folder / "change_mask.png") as mask:
                assert mask.mode == "1" and not (np.asarray(mask) & ~valid).any()
            maps += 1
        totals.update(counts)
        print(f"{identifier}: 32 rows, exact native crops and masks, {dict(counts)}")
assert sum(totals.values()) == 160 and totals["NOT_ASSESSABLE"] == 22
assert pair_count == 138 and maps == 3
print(f"160 evidence rows, {pair_count} native crop pairs, {maps} verified change maps")
'@ | .\.venv\Scripts\python.exe -
```

The check reported 11 matching raw SHA-256 hashes, 160 evidence rows, 138 pixel-exact native crop pairs with validity and stencil masks, and three verified change maps.

## Step 6 recommendations

Use the indexed native crop pairs, validity masks, expected geometry, and best candidate boxes as inputs for the planned local model evaluation. Include uncertainty and alpha metadata in each case. Score the language model against independently reviewed labels on new photos before using it to resolve any uncertain component. Include examples of repeated hardware, reflected highlights, empty mounting locations and very small stencils. Keep the shared-pixel variants in the same evaluation split. Collect more landmarks per visible plane and explicit empty-reference evidence for reliable absence assessment.
