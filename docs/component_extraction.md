# CAD component extraction

The extractor creates native-resolution CAD references for later registration and mask projection. It uses only the manifest's CAD image, stencil mask and JSON mapping. The dataset loader applies the explicit `TestCase2` mask reference override. Photo variants enter neither extraction nor verification.

## Stencils, geometry and crop representation

The mask is a uint8 RGB image with pixels `(StencilValue, 0, 0)`. Black is background. Extraction rejects unsupported channel combinations, CAD/mask size mismatch, duplicate names or stencil IDs, and unmapped non-background IDs. It compares all three channels for exact equality. The authoritative binary masks use the original pixel grid and retain every foreground pixel, including isolated pixels and holes.

- Positions use `(x, y)` in original image coordinates, starting at the top left. Array indices use `[y, x]` and dimensions in metadata use `[width, height]`.
- Bounds use `[x0, y0, x1, y1]` with exclusive maxima. Pixel centers lie at integer coordinates. A centroid is the mean of the original foreground pixel-center coordinates.
- Foreground islands use 8-connectivity, including diagonal neighbors. Each island has its own area, bounds and centroid. Regions are ordered by top-left position with geometric tie breakers. Contours include outlines around foreground and holes and are intended for display. The binary crop is the authoritative region.
- Padding on each axis is the configured fixed pixel amount plus the ceiling of the fraction times the bounding-box width or height on that axis. Clipping stays within the original image. The crop origin is the padded top-left position. Add it to a crop-local coordinate to recover its image coordinate, or subtract it for the inverse.
- The context crop stores the original CAD pixels and channels. The component-only crop retains CAD values where the mask is true and fills all other channels with zero. Use the paired 1-bit PNG for geometric membership, including where the original CAD pixel is black.
- Components below 100 pixels and components with disconnected regions are flagged and retained. A zero-area stencil preserves its definition, has null box, centroid and crop geometry, and is `NOT_ASSESSABLE`. Its reconstructed mask is all false. Visible components are `UNCERTAIN` for physical inspection.

The iterator keeps one assembly's RGB stencil and CAD image in memory. It matches one stencil at a time, drops the temporary full-resolution match before calculating crop geometry, and copies only the padded CAD crop. The CLI retains metadata and small visualization tiles and writes individual crops as it goes. Disconnected islands far apart can produce large padded crops. Reconstruction allocates one full-resolution boolean array on demand.

## Commands and output

Run from the repository root. The first command extracts all configured assemblies with default padding. The second shows a custom single-assembly export.

```powershell
.\.venv\Scripts\python.exe scripts/extract_components.py --assembly all --output-dir outputs/components
.\.venv\Scripts\python.exe scripts/extract_components.py --manifest configs/dataset_manifest.json --dataset-root data/raw --assembly TestCase2 --output-dir outputs/components_custom --padding-pixels 12 --padding-fraction 0.1 --visualization-max-side 1400 --labels
```

`--no-visualizations` writes the reference crops and JSON only. Use a fresh output directory for exports with different options to keep earlier artifacts separate. The standard `outputs/` tree is ignored by Git.

Each assembly directory contains `components.json`, an index of all IDs, colors, geometry and relative artifact paths. Visible entries have three PNGs named by stencil ID. Assembly visualizations are `component_contours.png`, `component_boxes.png`, `component_mask_preview.png` and `component_contact_sheet.png`. The boxes can show optional ID labels, and the sheet shows stencil IDs and names for visible components. Colors distinguish IDs and carry no physical status meaning. Previews can be downscaled. Small regions can disappear in the sampled mask preview or overlap in display pixels. Crop exports and JSON remain at native resolution.

## Verification results

The Steps 1?2 baseline is commit `5b3b1ac17add5f424812d1646c8c348e85ee9c26`. The working tree was clean before implementation. The preflight suite passed all 33 tests in 2.49 s. The completed suite passed all 47 tests in 11.10 s, including both supplied assemblies. `pip check` reported no broken requirements.

| Assembly | Listed | Visible | Zero area | Artifacts | Bytes | Elapsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AI_sample_CAD | 32 | 29 | 3 | 92 | 36,299,362 | 6.323 s |
| TestCase2 | 32 | 22 | 10 | 71 | 18,696,500 | 3.493 s |
| Combined | 64 | 51 | 13 | 163 | 54,995,862 | 9.820 s |

Elapsed times are a single Windows run measured with `perf_counter`, including input decode, extraction, preview rendering and artifact writes. The total includes CLI setup after argument parsing. The Windows API reported a process-wide peak working set of 208,392,192 bytes, which includes the Python interpreter and libraries. It is a process-level measurement for the combined run.

All 64 areas, boxes and 8-connected region counts match the Step 1 inventory exactly. For non-null centroids the maximum measured difference on either axis was approximately 2.27e-13 pixels, below the 1e-9 pixel absolute tolerance. All 64 masks reconstructed pixel-for-pixel, including the 13 all-false stencils. This was checked both in memory and against the exported binary PNGs and crop origins. Both forms of CAD crop retain the expected pixel values. All 11 raw dataset SHA-256 hashes matched the Step 1 inventory.

### Reproduce the checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q --basetemp .venv/step3-verification-tests --tb=short --durations=5
.\.venv\Scripts\python.exe -m pip check
git status --short --branch
git log -1 --oneline
git show --stat HEAD
git check-ignore -v outputs/components/AI_sample_CAD/components.json outputs/components/TestCase2/component_contact_sheet.png
```

The measured extraction invoked the same CLI entry point using this PowerShell command. `GetProcessMemoryInfo` reports the peak working set through the end of extraction.

```powershell
@'
import ctypes
from ctypes import wintypes
from scripts.extract_components import main

class MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
            "PagefileUsage", "PeakPagefileUsage",
        )
    ]

ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
query = ctypes.windll.psapi.GetProcessMemoryInfo
query.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
query.restype = wintypes.BOOL
exit_code = main(["--assembly", "all", "--output-dir", "outputs/components"])
counters = MemoryCounters()
counters.cb = ctypes.sizeof(counters)
if query(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
    print(f"Process-wide peak working set: {counters.PeakWorkingSetSize:,} bytes")
else:
    print("Process-wide peak working set unavailable")
raise SystemExit(exit_code)
'@ | .\.venv\Scripts\python.exe -
```

The export and dataset integrity checks used the following command.

```powershell
@'
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from cadinspect.dataset import Dataset

root = Path("data/raw")
inventory = json.loads(Path("reports/dataset_inventory.json").read_text())
actual = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in root.rglob("*") if p.is_file()}
assert actual == {name: row["sha256"] for name, row in inventory["files"].items()}
print(f"Raw integrity: {len(actual)} SHA-256 hashes match Step 1")
dataset = Dataset.from_manifest(Path("configs/dataset_manifest.json"))
out = Path("outputs/components")
for sample in dataset.manifest.assemblies:
    source = next(group for group in inventory["samples"]
                  if sample.mask.as_posix() in group["roles"]["mask"])
    expected = {row["StencilValue"]: row for row in source["mask_analysis"]["components"]}
    folder = out / sample.id
    rows = json.loads((folder / "components.json").read_text(encoding="utf-8"))["components"]
    assert set(expected) == {row["stencil_value"] for row in rows}
    assert len(rows) == len(expected) == 32
    stencils, _ = dataset.load_sample_image(sample, "mask")
    cad, _ = dataset.load_sample_image(sample, "cad")
    assert not np.any(stencils[:, :, 1:])
    red = stencils[:, :, 0]
    max_delta = 0.0
    visible = 0
    for row in rows:
        value = row["stencil_value"]
        original = expected[value]
        assert row["area_px"] == original["area_px"]
        assert row["bbox_xyxy_exclusive"] == original["bbox_xyxy_exclusive"]
        assert row["region_count"] == original["regions_8_connected"]
        assert sum(region["area_px"] for region in row["regions"]) == row["area_px"]
        result = np.zeros(red.shape, dtype=bool)
        if row["area_px"]:
            visible += 1
            assert row["inspection_status"] == "UNCERTAIN"
            delta = max(abs(a - b) for a, b in zip(row["centroid_xy"], original["centroid_xy"], strict=True))
            max_delta = max(max_delta, delta)
            x, y = row["crop_origin_xy"]
            w, h = row["crop_size_wh"]
            paths = row["artifacts"]
            with Image.open(folder / paths["binary_mask"]) as image:
                assert image.mode == "1"
                result[y:y+h, x:x+w] = image
            source_cad = cad[y:y+h, x:x+w]
            with Image.open(folder / paths["cad_context"]) as image:
                assert np.array_equal(image, source_cad)
            expected_pixels = np.where(result[y:y+h, x:x+w, None], source_cad, np.uint8(0))
            with Image.open(folder / paths["cad_component_only"]) as image:
                assert np.array_equal(image, expected_pixels)
        else:
            assert row["inspection_status"] == "NOT_ASSESSABLE"
            assert row["centroid_xy"] is None and not row["artifacts"]
        assert np.array_equal(result, red == value)
    assert max_delta <= 1e-9
    artifacts = [p for p in folder.iterdir() if p.is_file()]
    assert len(artifacts) == 3 * visible + 5
    print(f"{sample.id}: {len(rows)}/32 masks exact; areas, boxes and region counts exact; "
          f"max centroid delta {max_delta:.3g} px; {len(artifacts)} files, "
          f"{sum(p.stat().st_size for p in artifacts):,} bytes")
    for path in sorted(folder.glob("component_*.png")):
        with Image.open(path) as image:
            print(f"  {path.name}: {image.width}x{image.height}")
'@ | .\.venv\Scripts\python.exe -
```

## Limitations

A stencil records visible pixels in one CAD view. Occluded or omitted geometry cannot be recovered from a zero-area entry. Fragmentation originates in the supplied masks and can make a whole-component box or centroid weak evidence for future matching. The project has no real-image registration, physical presence inference or per-photo ground truth at this stage.
