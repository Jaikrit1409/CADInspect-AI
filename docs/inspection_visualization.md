# Inspection visualization

Step 8 reads the corrected Step 7D.3 inspection contract at `outputs/step7d/hybrid_corrected/inspection.json`, the configured CAD images and original stencil BMPs, and the saved Step 4 projection masks referenced in the contract. The command uses the core Python environment and performs display rendering without inference.

## Commands

Run these commands from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe scripts/visualize_inspection.py --all
.\.venv\Scripts\python.exe scripts/visualize_inspection.py --case AI_sample_CAD__TestImage2 --output-dir outputs/step8_image2
.\.venv\Scripts\python.exe scripts/visualize_inspection.py --case TestCase2 --opacity 0.5 --contour-thickness 3 --no-labels --output-dir outputs/step8_testcase2
```

`--all` is the default. `--case` takes the exact inspection `photo_id`. The defaults are 0.65 opacity, a two-pixel inner contour, and component labels. Opacity sets the geometry blend. Labels use a fixed high-contrast stroke. Use `--no-labels` on dense views and keep the separate legend available. Relative command paths resolve from the workspace root. The `--workspace`, `--inspection`, and `--dataset-manifest` options support a relocated workspace or integration fixture.

## Reading the overlays

| Status | Color | Display meaning |
| --- | --- | --- |
| `PRESENT` | Green | Saved decision of component presence |
| `ABSENT` | Red | Saved absence decision at the expected missing-component location |
| `UNCERTAIN` | Amber | Saved abstention, also marked with `?` on component labels |
| `NOT_ASSESSABLE` | Gray | Saved record without sufficient assessable evidence |

CAD geometry uses the matching bytes of the original stencil. A light tint and inner contour preserve gaps, holes, and detached regions. On photographs, outlines represent expected CAD projections. The renderer uses the saved projection bounds when the contract records bounds and has no saved raster path. A square marks a saved expected site. Diamonds mark plausible alternative locations, including competing classical matches. A cross marks a separately saved structural candidate. A saved observed contour can accompany the cross when the component identity evidence supports it. A cross can coexist with alternative diamonds. Candidate markers represent tentative evidence, and no hardware pixels are claimed for a red absence overlay.

The apparent fill color depends on the original material. The TestCase2 central cover (`TestCase2--002`, stencil 2) is `UNCERTAIN`. At native pixel (1400, 1000), the original RGB (118, 49, 74) blends with amber (243, 187, 85) at 29.25% interior opacity to produce RGB (155, 89, 77). The reddish appearance comes from the material showing through the amber tint. Use the legend and component status to interpret blended colors. The frozen dataset contains zero `ABSENT` records.

RGB and RGBA outputs retain their native dimensions and channel modes. Geometry and labels respect RGBA pixels with alpha below 255. A zero-area component remains listed in the legend and manifest with no geometry. The label placer can skip a label when nearby positions are full or invalid. At close sites, marker outlines can overlap, so use native crops and the legend for detailed review.

## Outputs

```text
outputs/step8/
  <photo_id>/
    annotated_cad.png
    annotated_photo.png
    cad_legend.png
    photo_legend.png
  contact_sheet.png
  visualization_manifest.json
```

The annotated PNGs are native-resolution. The contact sheet uses thumbnails of at most 520 pixels on the long side and is intended for overview review. Legibility of component labels should be checked at native scale. A single-case run writes the same structure with one pair in the contact sheet. The manifest describes the cases selected in the current run. Use a separate output directory for subset runs to keep the full-run manifest available.

The manifest records input and artifact SHA-256 hashes, source and artifact sizes, all four status counts, the rendering configuration, warnings, and elapsed runtime. Geometry counts are counts of component records. A record can contribute to multiple geometry types, and a record with several alternative markers contributes once to the plausible-locations type. Records without renderable geometry are individually listed for each view. Paths to source files are relative to the workspace when possible. Artifact paths are relative to the output directory. The image artifact statistics exclude the manifest itself. Runtime includes rendering, PNG export, and artifact hashing through completion of the contact sheet. Peak memory measures the CLI process.

## Frozen dataset and synthetic fixtures

The actual five-case dataset has 160 component records, with 138 `UNCERTAIN`, 22 `NOT_ASSESSABLE`, and zero `PRESENT` or `ABSENT`. The 22 zero-area entries appear in both legends for their corresponding cases. The `TestCase2--031` photograph annotation includes saved structural evidence for a candidate opening, while its inspection decision remains `UNCERTAIN`. The overlays represent the saved registration and evidence, so an expected contour can be offset from visible hardware.

The `PRESENT` and `ABSENT` test examples under `outputs/step8a/synthetic/` are synthetic fixtures. The inspection visualization provides a review of the frozen evidence and does not establish part-level detection accuracy.
