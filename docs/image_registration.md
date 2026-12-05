# Image registration and CAD mask projection

Step 4 estimates CAD-to-photo geometry, reports registration quality and projects expected CAD stencil locations. A projection carries geometric coverage information only. Physical presence and absence classification is outside this step.

## Image review

| Input | Observed in the images and Step 3 previews | Implication for registration |
| --- | --- | --- |
| `AI_sample_CAD` primary | The photograph and CAD show the front of an open box and an interior wall with three slots. The real photograph has a patterned background, reflections and an extra strip under the front face. The CAD has an opaque black background. | Outer front-rim corners and lower front-panel edge turns provide fit points. Slot tips are check points on a separate surface. The depth of the interior and protruding hardware can introduce local parallax. |
| `TestCase2` primary | Both views show a near-frontal outer panel and a smaller center plate. The room and cushion add background features. CAD colors emphasize the center panel. Perspective, edge shading, upper hole outlines and lower fastener reflections differ. | The outer front face is approximately planar in the visible view. Its corner locations support a single-plane fit. Bevels, side hardware and the raised center panel can deviate from it. |
| Three `AI_sample_CAD` variants | The framing is unchanged and photo changes are localized near upper hardware. `TestImage2` contains non-opaque pixels. | The base landmark coordinates can be reused for these three specific images. Each of the seven 33 ? 33 RGBA neighborhoods was verified byte-for-byte against the base photo. The rest of each variant is a separate registration and coverage case. |

The supplied images have matching CAD and real dimensions within each group. Equal dimensions leave the alignment unverified. Plane geometry and depth-related parallax are inferences from visible surfaces. Camera calibration and physical pose measurements were unavailable.

## Coordinates and models

All points are native-resolution `[x, y]` pixel centers with the origin at the upper left. The 3 ? 3 matrix maps the column vector `[x_cad, y_cad, 1]` to homogeneous photo coordinates. Divide the first two output coordinates by the third. Array indices follow `[y, x]`.

- Identity is diagnostic only. It gives an overlay and held-out residual baseline and never authorizes a mask projection.
- Similarity estimates translation, rotation and uniform scale from at least two distinct pairs. Affine adds shear and anisotropic scale and needs at least three non-collinear pairs.
- Homography supports projective distortion of a plane and needs at least four suitable pairs. Multiple assembly planes can require separate transforms in a later step.
- The fitting path uses OpenCV estimators with RANSAC. Redundant correspondences allow inconsistent pairs to be rejected. An exactly determined four-corner homography has no spare fit correspondences for outlier rejection. Holdouts and overlays are particularly important in this case.
- Validation checks finite coefficients, a stable normalized inverse, the absence of a projective horizon over the source frame, and orientation and scale of the normalized local Jacobians. It rejects reflection, excessive anisotropy and extreme scale. [OpenCV geometric estimation documentation](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

## Manual landmarks

`configs/landmarks/AI_sample_CAD.json` and `configs/landmarks/TestCase2.json` contain four fit landmarks and three held-out landmarks per assembly, picked by inspecting native-pixel grids and enlarged patches. Coordinates are approximate hand-picked image landmarks. The TestCase2 lower fastener centers are used only as holdouts. The first assembly's slot tips test the fit away from the front plane.

Each JSON file is an object with a `fit` list and an optional `held_out` list. Each entry contains a `cad` and a `real` two-number array and may include a string `label`. Record saved points against original PNG pixels. Use a viewer that displays native coordinates, or crop and zoom with a labeled native grid. Prefer widely separated stable edge turns over repeated hardware. Keep separate points for held-out checks, including points on other visible planes if checking a global fit. Start with the two supplied files as format examples. The loader checks bounds, uniqueness across fit and holdout, point counts and degenerate configurations. A new photo needs its own reviewed correspondence file or verified reuse of an existing one.

## Automatic matching and quality

SIFT uses L2 distance and ORB uses Hamming distance. Both use a 0.75 two-neighbor ratio and mutual ratio matching by default. Duplicate keypoint positions are removed. CAD keypoints are restricted to the stencil foreground with a small display-scale margin for edges. RGB is converted to grayscale, and transparent input pixels are masked, cleared before resizing and excluded with a margin around invalid photo regions. The optional `--real-roi` restricts photo keypoints in native coordinates. The reported dataset comparison used the full photo window. Candidate matches count forward queries with two neighbors. Accepted matches count the pairs remaining after ratio, mutual, coordinate-uniqueness and held-out exclusion. When holdouts are supplied, automatic fit pairs with a center within 16 native pixels of a held-out point on either side are excluded. [OpenCV descriptor matching tutorial](https://docs.opencv.org/4.x/dc/dc3/tutorial_py_matcher.html)

Feature processing uses at most 1,600 pixels along the longer side by default. Native-to-processed coordinates use `s * (p + 0.5) - 0.5` independently on each axis, with scale derived from the actual rounded dimensions. Features are converted back before fitting, so RANSAC residuals and gates always use native photo pixels. The CLI defaults to four OpenCV worker threads.

The provisional gates require at least 10 automatic inliers or 4 manual inliers, an inlier ratio of at least 0.50, inlier RMSE at most 8 px, and at least 10% spatial hull coverage on both sides. The coverage denominators are the CAD foreground bounding area and the area of the transformed CAD support rectangle. At least 85% of sampled CAD foreground must map to in-frame valid-alpha photo pixels. When provided, held-out RMSE must be at most 25 px. The RANSAC distance is 8 px. Transform stability and plausibility are checked independently. These settings screen severe mismatches and remain provisional for component-scale use.

Each attempt has one of three states. `FAILED` covers unusable inputs, unavailable estimates or implausible matrices. `LOW_CONFIDENCE` covers diagnostic identity or candidates failing quality gates. Only `ACCEPTED` transforms can project masks. Model selection orders passing candidates by similarity, affine and then homography. Within the same complexity it prefers lower held-out RMSE when available, then larger spatial coverage and inlier ratio. Inlier mean, median and RMSE measure residuals on estimation pairs. Held-out errors refer to three separately picked image landmarks and include annotation uncertainty. Neither establishes real-image part-local accuracy.

## Binary mask projection

The source references retain their original geometry. A tight destination window is bounded by the projected half-pixel outer edges of the stencil's native bounds. The projector inverse-maps photo lattice coordinates, rounds on the native CAD lattice with nearest-even ties, subtracts the original crop origin and samples the binary crop. Native coordinates are used for every output tile, so changing padded source origin does not change sampling. Only one component is projected at a time. Outside-frame tiles are counted separately. Bounding boxes have exclusive maxima and centroids average in-frame foreground pixel centers.

Coverage distinguishes no CAD pixels, no sampled pixels, fully clipped, invalid alpha, partial overlap and fully valid in-frame support. The in-frame mask retains expected support over invalid alpha and the JSON gives `invalid_alpha_px` and `valid_area_px` separately. An empty reference exports no projected region. A small island can disappear when the projected scale is below one pixel. Detail and disconnected islands are otherwise sampled without morphology.

## Commands and exported diagnostics

Run from the repository root. The first command compares all methods and models for the primary TestCase2 photo. The second requests a manual-only variant run after checking landmark reuse.

```powershell
.\.venv\Scripts\python.exe scripts/register_images.py --assembly TestCase2 --landmarks configs/landmarks/TestCase2.json --write-masks
.\.venv\Scripts\python.exe scripts/register_images.py --assembly AI_sample_CAD --photo-variant TestImage2 --method manual --model auto --landmarks configs/landmarks/AI_sample_CAD.json --output-dir outputs/registration_manual --write-masks
```

Use `--manifest` and `--dataset-root` for alternate inputs, `--feature-max-side` for feature-processing size, `--preview-max-side` for diagnostic size, and `--help` for gates and matching options. `--full-resolution-overlay` adds an overlay on the native photo grid for an accepted registration. Use a fresh output directory when comparing different settings. Exit code 0 means an accepted transform, 2 means that no transform was accepted and diagnostics were written, and 1 means a configuration or I/O error.

Each run creates a folder under `outputs/registration/`; variant folders include their variant IDs. `registration.json` records every attempt, coordinates, metrics, failure reasons, configuration and timings. `registration_comparison.png` shows the unregistered pair. `registered_overlay.png` and `edge_alignment.png` show the selected transform or the labeled identity diagnostic. Landmark and feature images show correspondences, with separate RANSAC inlier images. `registration_quality.png` summarizes decisions. The projected contours, boxes and `projected_components.json` are labeled expected CAD geometry. Runs without accepted registration get explicitly labeled projection placeholders and an empty component list.

## Measured results

| Photo | Selected | Fit inliers | Fit RMSE | Held-out RMSE | Identity held-out RMSE | CAD/real spatial coverage | Valid CAD foreground / full image | In-frame / partial / no CAD | Alpha-invalid px | Total s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AI_sample_CAD | Manual homography | 4/4 | 0.00 | 15.47 | 10.44 | 57.1% / 57.3% | 100.00% / 97.50% | 29 / 0 / 3 | 0 | 9.757 |
| TestCase2 | Manual homography | 4/4 | 0.00 | 13.58 | 13.29 | 89.6% / 89.8% | 100.00% / 99.72% | 22 / 0 / 10 | 0 | 5.145 |
| AI_sample_CAD__TestImage | Manual homography | 4/4 | 0.00 | 15.47 | 10.44 | 57.1% / 57.3% | 100.00% / 97.50% | 29 / 0 / 3 | 0 | 8.448 |
| AI_sample_CAD__TestImage2 | Manual homography | 4/4 | 0.00 | 15.47 | 10.44 | 57.1% / 57.3% | 99.98% / 97.50% | 28 / 1 / 3 | 304 | 8.528 |
| AI_sample_CAD__TestImage3 | Manual homography | 4/4 | 0.00 | 15.47 | 10.44 | 57.1% / 57.3% | 100.00% / 97.50% | 29 / 0 / 3 | 0 | 8.331 |

Reprojection errors are in native photo pixels. The timings include decoding and artifact writes through the quality image. The final JSON write is excluded. No projected pixels were clipped for the five selected fits.

| Photo | SIFT features / matching s | ORB features / matching s | Model estimation s, all fits | CAD reference extraction s | Mask projection s |
| --- | ---: | ---: | ---: | ---: | ---: |
| AI_sample_CAD | 0.521 / 0.011 | 1.104 / 0.010 | 0.0008 | 0.773 | 1.558 |
| TestCase2 | 0.432 / 0.004 | 0.090 / 0.012 | 0.0003 | 0.342 | 0.724 |
| AI_sample_CAD__TestImage | 0.549 / 0.008 | 0.130 / 0.016 | 0.0004 | 0.748 | 1.395 |
| AI_sample_CAD__TestImage2 | 0.566 / 0.009 | 0.192 / 0.012 | 0.0005 | 0.745 | 1.410 |
| AI_sample_CAD__TestImage3 | 0.501 / 0.007 | 0.115 / 0.010 | 0.0005 | 0.754 | 1.387 |

The combined process-wide Windows peak working set was 824,184,832 bytes, including the interpreter, libraries, original images and diagnostics. This is a measured resident-memory high-water mark for all five cases in a single process.

### Correspondence and model breakdown

Every photo was evaluated with diagnostic identity plus similarity, affine and homography for manual, SIFT and ORB. The tables summarize the native-pixel error metrics and decisions. A dash means the metric did not apply or the fit failed before it could be calculated. Per-attempt valid coverage, matrices, timings and reasons are in each registration JSON.

#### AI_sample_CAD

| Method | Model | CAD / real keypoints | Candidates | Pairs | Inliers | Inlier ratio | Inlier mean / median / RMSE | Held-out RMSE | State and reasons |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| identity | identity | - | - | 0 | 0 | - | - / - / - | 10.44 | LOW_CONFIDENCE (diagnostic_only) |
| manual | similarity | - | - | 4 | 2 | 0.50 | 0.00 / 0.00 / 0.00 | 15.19 | LOW_CONFIDENCE (too_few_inliers, low_spatial_coverage) |
| manual | affine | - | - | 4 | 3 | 0.75 | 0.00 / 0.00 / 0.00 | 19.88 | LOW_CONFIDENCE (too_few_inliers) |
| manual | homography | - | - | 4 | 4 | 1.00 | 0.00 / 0.00 / 0.00 | 15.47 | ACCEPTED |
| sift | similarity | 141 / 3500 | 141 | 2 | 2 | 1.00 | 0.00 / 0.00 / 0.00 | 7504.49 | LOW_CONFIDENCE (too_few_inliers, low_spatial_coverage, low_valid_coverage, large_held_out_error) |
| sift | affine | 141 / 3500 | 141 | 2 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| sift | homography | 141 / 3500 | 141 | 2 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| orb | similarity | 462 / 3501 | 462 | 1 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| orb | affine | 462 / 3501 | 462 | 1 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| orb | homography | 462 / 3501 | 462 | 1 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |

#### TestCase2

| Method | Model | CAD / real keypoints | Candidates | Pairs | Inliers | Inlier ratio | Inlier mean / median / RMSE | Held-out RMSE | State and reasons |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| identity | identity | - | - | 0 | 0 | - | - / - / - | 13.29 | LOW_CONFIDENCE (diagnostic_only) |
| manual | similarity | - | - | 4 | 3 | 0.75 | 2.54 / 2.49 / 2.60 | 19.30 | LOW_CONFIDENCE (too_few_inliers) |
| manual | affine | - | - | 4 | 3 | 0.75 | 0.00 / 0.00 / 0.00 | 13.87 | LOW_CONFIDENCE (too_few_inliers) |
| manual | homography | - | - | 4 | 4 | 1.00 | 0.00 / 0.00 / 0.00 | 13.58 | ACCEPTED |
| sift | similarity | 88 / 2368 | 88 | 1 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| sift | affine | 88 / 2368 | 88 | 1 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| sift | homography | 88 / 2368 | 88 | 1 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| orb | similarity | 507 / 3500 | 507 | 0 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| orb | affine | 507 / 3500 | 507 | 0 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| orb | homography | 507 / 3500 | 507 | 0 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |

#### AI_sample_CAD__TestImage

| Method | Model | CAD / real keypoints | Candidates | Pairs | Inliers | Inlier ratio | Inlier mean / median / RMSE | Held-out RMSE | State and reasons |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| identity | identity | - | - | 0 | 0 | - | - / - / - | 10.44 | LOW_CONFIDENCE (diagnostic_only) |
| manual | similarity | - | - | 4 | 2 | 0.50 | 0.00 / 0.00 / 0.00 | 15.19 | LOW_CONFIDENCE (too_few_inliers, low_spatial_coverage) |
| manual | affine | - | - | 4 | 3 | 0.75 | 0.00 / 0.00 / 0.00 | 19.88 | LOW_CONFIDENCE (too_few_inliers) |
| manual | homography | - | - | 4 | 4 | 1.00 | 0.00 / 0.00 / 0.00 | 15.47 | ACCEPTED |
| sift | similarity | 141 / 3500 | 141 | 2 | 2 | 1.00 | 0.00 / 0.00 / 0.00 | 7504.49 | LOW_CONFIDENCE (too_few_inliers, low_spatial_coverage, low_valid_coverage, large_held_out_error) |
| sift | affine | 141 / 3500 | 141 | 2 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| sift | homography | 141 / 3500 | 141 | 2 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| orb | similarity | 462 / 3500 | 462 | 1 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| orb | affine | 462 / 3500 | 462 | 1 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| orb | homography | 462 / 3500 | 462 | 1 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |

#### AI_sample_CAD__TestImage2

| Method | Model | CAD / real keypoints | Candidates | Pairs | Inliers | Inlier ratio | Inlier mean / median / RMSE | Held-out RMSE | State and reasons |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| identity | identity | - | - | 0 | 0 | - | - / - / - | 10.44 | LOW_CONFIDENCE (diagnostic_only) |
| manual | similarity | - | - | 4 | 2 | 0.50 | 0.00 / 0.00 / 0.00 | 15.19 | LOW_CONFIDENCE (too_few_inliers, low_spatial_coverage) |
| manual | affine | - | - | 4 | 3 | 0.75 | 0.00 / 0.00 / 0.00 | 19.88 | LOW_CONFIDENCE (too_few_inliers) |
| manual | homography | - | - | 4 | 4 | 1.00 | 0.00 / 0.00 / 0.00 | 15.47 | ACCEPTED |
| sift | similarity | 141 / 3498 | 141 | 2 | 2 | 1.00 | 0.00 / 0.00 / 0.00 | 7504.49 | LOW_CONFIDENCE (too_few_inliers, low_spatial_coverage, low_valid_coverage, large_held_out_error) |
| sift | affine | 141 / 3498 | 141 | 2 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| sift | homography | 141 / 3498 | 141 | 2 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| orb | similarity | 462 / 3500 | 462 | 1 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| orb | affine | 462 / 3500 | 462 | 1 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| orb | homography | 462 / 3500 | 462 | 1 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |

#### AI_sample_CAD__TestImage3

| Method | Model | CAD / real keypoints | Candidates | Pairs | Inliers | Inlier ratio | Inlier mean / median / RMSE | Held-out RMSE | State and reasons |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| identity | identity | - | - | 0 | 0 | - | - / - / - | 10.44 | LOW_CONFIDENCE (diagnostic_only) |
| manual | similarity | - | - | 4 | 2 | 0.50 | 0.00 / 0.00 / 0.00 | 15.19 | LOW_CONFIDENCE (too_few_inliers, low_spatial_coverage) |
| manual | affine | - | - | 4 | 3 | 0.75 | 0.00 / 0.00 / 0.00 | 19.88 | LOW_CONFIDENCE (too_few_inliers) |
| manual | homography | - | - | 4 | 4 | 1.00 | 0.00 / 0.00 / 0.00 | 15.47 | ACCEPTED |
| sift | similarity | 141 / 3500 | 141 | 2 | 2 | 1.00 | 0.00 / 0.00 / 0.00 | 7504.49 | LOW_CONFIDENCE (too_few_inliers, low_spatial_coverage, low_valid_coverage, large_held_out_error) |
| sift | affine | 141 / 3500 | 141 | 2 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| sift | homography | 141 / 3500 | 141 | 2 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| orb | similarity | 462 / 3500 | 462 | 1 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| orb | affine | 462 / 3500 | 462 | 1 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |
| orb | homography | 462 / 3500 | 462 | 1 | 0 | - | - / - / - | - | FAILED (insufficient_matches) |

### Visual assessment and limitations

The front-panel turns align by construction under the selected homographies. In the first assembly the overlays track the front body and roughly follow the rear slot tips. The lower real strip extends beyond the CAD panel trace and offsets remain around the fastener rims and interior hardware. The variants reproduce this overall geometry. The localized upper hardware changes remain visible in the photo comparison, and `TestImage2` has one projected region intersecting 304 non-opaque pixels. In TestCase2 the outer rectangle and center plate broadly coincide. The upper hole outlines and lower reflective head boundaries have local offsets from the expected CAD silhouettes.

Identity had a smaller held-out RMSE in both assemblies. The selected manual homographies are the only candidates that met the provisional gates and aligned all four annotated front-face turns simultaneously. Their near-zero fit residual follows from using four points for a four-point homography. The selected model has no demonstrated accuracy advantage on the sparse held-out landmarks. The result is suitable as a front-face coordinate baseline with roughly 14?15 px held-out RMSE. Several stencil regions are much smaller than that uncertainty. The three variants share landmark neighborhoods, so they add limited evidence about camera or viewpoint generalization.

Neither automatic method crossed the threshold on any image. SIFT retained at most two mutually consistent pairs per photo, and ORB retained at most one. For the first group, the two-point SIFT similarity had a near-zero error on its own two points but exceeded 7,500 px held-out RMSE. The pipeline withheld its projections. Plain background removal, lighting differences, flat CAD surfaces and repeated hardware are possible contributors to poor feature transfer. The manually guided result does not establish an automatic inspection path.

For Step 5, add more spatially distributed landmarks on each inspectable face and validate those projections on independently acquired photos. Set uncertainty limits relative to local stencil size and measured registration error. Treat tiny, heavily fragmented, occluded and alpha-obscured regions as unresolved until those limits are demonstrated. Start with geometric checks on the front plane and evaluate separate transforms before using evidence from other surfaces. Keep the repeated-photo variants in the same evaluation split.

### Verification

The approved Step 3 commit is `1d6ce17ae575ad98c7dfb483849e79377e950048`. The preflight suite passed 47 tests in 10.23 seconds. The final suite passed 77 in 12.12 seconds. All 11 raw SHA-256 hashes match Step 1. All 160 projection rows, including the 22 empty CAD references repeated across the five photos, match independent native-grid sampling. The 138 exported mask PNGs are 1-bit, and the validator confirmed their areas, cropped bits and alpha-overlap counts.

```powershell
.\.venv\Scripts\python.exe -m pytest -q --basetemp .venv/step4-preflight --tb=short
.\.venv\Scripts\python.exe -m pytest -q --basetemp .venv/step4-final-tests --tb=short --durations=5
.\.venv\Scripts\python.exe -m pip check
git status --short --branch
git log -1 --oneline
git show --stat HEAD
git diff --check
git check-ignore -v outputs/registration/AI_sample_CAD/registration.json data/raw/AI_sample_CAD/BG_00.png .venv/Scripts/python.exe .pytest_cache/v/cache/nodeids
git ls-files outputs data/raw .venv
git diff --cached --name-only
git remote -v
```

The exact measured invocation below ran all five cases in the same Python process and read the Windows process peak working set.

```powershell
@'
import ctypes
from ctypes import wintypes
from scripts.register_images import main

class Counters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in
        ("peak", "working", "peak_paged", "paged", "peak_nonpaged", "nonpaged",
         "pagefile", "peak_pagefile")
    ]

ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
query = ctypes.windll.psapi.GetProcessMemoryInfo
query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
query.restype = wintypes.BOOL
cases = [("AI_sample_CAD", None), ("TestCase2", None),
         ("AI_sample_CAD", "TestImage"), ("AI_sample_CAD", "TestImage2"),
         ("AI_sample_CAD", "TestImage3")]
codes = []
for assembly, variant in cases:
    args = ["--assembly", assembly, "--method", "compare", "--model", "auto", "--write-masks", "--landmarks", f"configs/landmarks/{assembly}.json"]
    if variant:
        args += ["--photo-variant", variant]
    code = main(args)
    print(f"Exit code: {code}", flush=True)
    codes.append(code)

memory = Counters()
memory.cb = ctypes.sizeof(memory)
if query(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(memory), memory.cb):
    print(f"Process-wide peak working set across five images: {memory.peak:,} bytes")
raise SystemExit(int(any(code not in (0, 2) for code in codes)))
'@ | .\.venv\Scripts\python.exe -
```

The independent export and raw-integrity verification used the following command.

```powershell
@'
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from cadinspect.dataset import Dataset
from cadinspect.registration import alpha_valid

raw = Path("data/raw")
inventory = json.loads(Path("reports/dataset_inventory.json").read_text())
assert {p.relative_to(raw).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in raw.rglob("*") if p.is_file()} == {
            name: row["sha256"] for name, row in inventory["files"].items()}
print("All 11 raw SHA-256 hashes match Step 1")
dataset = Dataset.from_manifest(Path("configs/dataset_manifest.json"))
for folder in sorted(Path("outputs/registration").iterdir()):
    report = json.loads((folder / "registration.json").read_text())
    block = json.loads((folder / "projected_components.json").read_text())
    if not block["registration_accepted"]:
        assert not block["components"]
        print(f"{folder.name}: projection withheld")
        continue
    sample = next(item for item in dataset.manifest.assemblies if item.id == report["assembly_id"])
    variant = next((item for item in dataset.manifest.variants
                    if item.id == report["photo_variant_id"]), None)
    if variant:
        photo, _ = dataset.load_variant_image(variant)
    else:
        photo, _ = dataset.load_sample_image(sample, "real")
    real_size = photo.shape[1::-1]
    valid = alpha_valid(photo, report["configuration"]["min_alpha"])
    stencil, _ = dataset.load_sample_image(sample, "mask")
    selected = next(item for item in report["attempts"]
                    if all(item[key] == value for key, value in report["selected"].items()))
    # Independently map the full photo lattice with OpenCV point projection.
    inverse = np.linalg.inv(np.array(selected["matrix"]))
    width, height = real_size
    native = np.zeros((height, width), dtype=np.uint8)
    for y in range(0, height, 128):
        end = min(height, y + 128)
        yy, xx = np.mgrid[y:end, :width]
        xy = np.stack((xx, yy), axis=-1).reshape((-1, 1, 2)).astype(np.float64)
        mapped = np.rint(cv2.perspectiveTransform(xy, inverse)).reshape((-1, 2))
        mask = ((mapped >= 0) & (mapped < stencil.shape[1::-1])).all(axis=1)
        coords = mapped[mask].astype(np.intp)
        native[y:end].reshape(-1)[mask] = stencil[coords[:, 1], coords[:, 0], 0]
    assert len(block["components"]) == 32
    for row in block["components"]:
        expected = native == row["reference_stencil"]
        assert int(expected.sum()) == row["area_px"]
        if row["mask_path"]:
            x0, y0, x1, y1 = row["bbox_xyxy_exclusive"]
            assert row["origin_xy"] == [x0, y0]
            with Image.open(folder / row["mask_path"]) as mask:
                assert mask.mode == "1"
                assert np.array_equal(np.asarray(mask), expected[y0:y1, x0:x1])
        if valid is not None:
            assert int(np.count_nonzero(expected & ~valid)) == row["invalid_alpha_px"]
    print(f"{folder.name}: 32/32 rows equal the independent native-grid stencil projection")
'@ | .\.venv\Scripts\python.exe -
```
