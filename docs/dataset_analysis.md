# CADInspect AI dataset exploration

## Inventory

The recursive scan of `data/raw/` found **11 files totaling 111,927,457 bytes (106.74 MiB)**. There are seven PNGs, two BMPs and two JSON files. All images decoded and both JSON files parsed. SHA-256 found no identical files and there were no duplicate roles within either group.

There are zero groups matching the requested filename suffixes, so all 11 files are unmatched under that convention. Using the delivered filenames, there are two readable, file-complete candidate groups, zero incomplete four-file groups and three additional photos associated with the first group. Each additional photo lacks a dedicated CAD image, mask and mapping. After association, there are zero unclassified files. The second group's JSON references a missing filename, so only one group has a directly named mask-to-JSON link.

| Directory under `data/raw/` | Role assignments | Additional photos |
| --- | --- | --- |
| `AI_sample_CAD/` | `BG_00.png` (real), `FG_00.png` (CAD), `Mask_00_00.bmp` (mask), `0000.json` (mapping) | `BG_00_TestImage.png`, `BG_00_TestImage2.png`, `BG_00_TestImage3.png` |
| `AI_sample_CAD/TestCase2/` | Same four filenames. The mapping key is `0000_00.bmp`. The sole local BMP is `Mask_00_00.bmp`, used as the inferred match. | None |

Directory and the delivered image index `00` identify each group. Real and CAD roles are inferred from image content. The inventory JSON lists all relative input paths, hashes, sizes, decoded image metadata, raw JSON mappings and validation results.

## Image characteristics

| Group | Real photo(s) | CAD | Mask | Width/height |
| --- | --- | --- | --- | --- |
| `AI_sample_CAD` | 4032 × 3024 | 4032 × 3024 | 4032 × 3024 | 1.333333 |
| `TestCase2` | 2902 × 2176 | 2902 × 2176 | 2902 × 2176 | 1.333640 |

Within each group, the dimensions and aspect ratio are identical across roles. The second group is 1,130 pixels narrower and 848 pixels shorter, with an aspect ratio difference of about 0.000306. Every real/CAD image is PNG with four decoded RGBA channels of type uint8. All are fully opaque except `BG_00_TestImage2.png` (alpha spans 0–255). Each BMP decodes as three RGB uint8 channels. The CAD images have opaque black backgrounds and the masks have black background pixels.

Visual review used a temporary local contact sheet. In the first group, both views are oblique and show the front panel and open top. The CAD front visibly ends above the photo's base strip, and panel edges and hardware centers differ in image position. The photo has patterned fabric, uneven illumination and metallic reflections, while the CAD uses dark blue surfaces and more uniform shading. The three variants retain the same composition. In `TestCase2`, both views are near frontal with slight perspective. The real image shows a gray enclosure, uneven highlights, a patterned cushion and room clutter. The CAD uses blue and magenta panels with yellow hardware. Two upper mounting positions look like holes in the photo and have fasteners in the CAD. This is visual evidence to verify during labeling.

The aligned-size real/CAD files still require geometric registration. No transform or landmark accuracy was measured. The mask and CAD silhouettes appear similar at preview scale, but precise mask-to-CAD registration was not measured either.

Variant comparison uses the maximum absolute difference across decoded RGB channels at corresponding pixel coordinates. Alpha was inspected separately.

| Variant | Pixels with any RGB change | Bounding box of changes over 20, in source pixels | Visual observation |
| --- | ---: | --- | --- |
| TestImage | 104,147 | `[2592, 874, 2952, 1150]` | Upper-right fastener appearance is removed or obscured |
| TestImage2 | 154,128 | `[2592, 846, 3024, 1187]` | Upper-right hardware appearance changes, with non-opaque pixels in the image |
| TestImage3 | 37,825 | `[1425, 949, 1637, 1165]` | Upper-left hardware appearance changes |

Localized changes establish that these variants share most decoded RGB pixels with the base image. The changes do not establish physical removal or the identity of an affected component.

## Mapping schema and mask validation

Each JSON document is an object with exactly one string key intended to name a BMP file. Its value is an array of records with exactly the fields `NodeId` (integer, always 0 here), `Name` (nonempty string) and `StencilValue` (integer, unique within each mapping and spanning 1–32). There are 32 records per group. There are no repeated JSON object keys, repeated component names, duplicate stencil values or structurally invalid rows. Repeated `NodeId: 0` means that field cannot identify an individual instance in this dataset. All names and values are recorded in the inventory JSON.

The stored mask encoding is RGB `(StencilValue, 0, 0)`. The ID is the red byte, so conversion to luminance would change or collapse IDs. Value 0 is inferred to be background because it occupies the exterior and all four corners and has no mapping. It is the only unmapped value. Exact unique values include 0 and every integer from 1 to 32 except the missing IDs listed below for each group.

| Group | Listed / visible / zero-area | Mapped IDs missing from BMP | Unmapped background pixels | Disconnected IDs | IDs with 1–99 px | Visible area range |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `AI_sample_CAD` | 32 / 29 / 3 | 29, 30, 31 | 9,276,427 | 21 | 3 | 18–2,672,169 px |
| `TestCase2` | 32 / 22 / 10 | 1, 3, 6, 10, 12, 13, 18, 20, 26, 27 | 4,022,494 | 18 | 7 | 24–1,683,406 px |

The inventory records each component's area, image fraction, native-pixel bounding box, centroid, 8-connected region count and largest region area. Coordinates start at the top left, with exclusive maximum bounds `[x0, y0, x1, y1]`. Zero-area IDs have null bounds and centroids. The configurable 100 px cutoff is an exploratory flag at native resolution. For example, the first group's `side_cover` occupies 4,333 px across 925 regions, with only 181 px in its largest region. The second group's `Bolts_M10_4` occupies 1,746 px across 366 regions, with 16 px in its largest region. Fragmentation can make the whole-ID box and centroid weak cues for inspection. Each mask pixel stores a single ID, so separate IDs cannot share a pixel. Physical occlusion and overlap in projection before rendering cannot be recovered from this encoding. Zero-area IDs may reflect occlusion, framing or export behavior.

## Technical feasibility

| Method | Assessment on this dataset |
| --- | --- |
| OpenCV registration | Start with corresponding corners or slot endpoints on stable faces. Estimate a separate transform per visible plane where needed. The open box and protruding fasteners introduce depth and parallax that a single homography cannot generally capture. Check projected landmarks against held-out points and report alignment error relative to the smallest usable part. |
| SIFT, ORB and RANSAC | Test SIFT first for automatic correspondence, with ORB as a faster baseline. Repeated fasteners, flat CAD surfaces and textured photo backgrounds can yield weak or incorrect matches. Restrict matching to the assembly, use RANSAC to filter outliers, and check inlier spread and reprojection error. [OpenCV feature matching](https://docs.opencv.org/4.0.1/dc/dc3/tutorial_py_matcher.html) |
| Template matching | Raw CAD intensity templates are a poor starting point given the different materials and lighting. Local gradient templates may help after alignment on distinct shapes. Repeated hardware and holes can generate misleading scores. |
| Edge-based matching | Project visible CAD regions and look for local contour or gradient evidence at full resolution. Outline evidence is less dependent on color, but highlights and holes can mimic fastener edges, and low contrast or fragmentation can erase expected boundaries. Treat fragmented IDs without a usable footprint as uncertain. |
| DINOv2 | Candidate for broad cross-domain correspondence or comparing larger aligned crops where classical scores are ambiguous. Downsampling and patch features can lose the smallest visible regions. Repeated fasteners still need position constraints and benchmark validation. [DINOv2 research project](https://dinov2.metademolab.com/) |
| SAM 2 | A projected point or box could prompt a photo segmentation for an ambiguous larger region. The output gives a region proposal, and additional evidence is needed for identity and presence. Tight clusters and tiny fragmented labels are difficult cases. [SAM 2 official repository](https://github.com/facebookresearch/sam2) |
| Hybrid | Use classical registration and local checks as the baseline and test pretrained features only on failure cases that have enough visible support. This keeps the alignment and presence errors measurable independently. |

**Recommended baseline for a later step:** use manual landmarks for these two groups to establish a defensible registration baseline, then project the CAD masks with nearest-neighbor interpolation and inspect local edge or shape evidence around each sufficiently visible part. Use full-resolution crops for small hardware and an uncertain outcome when alignment, occlusion, alpha or mask support makes a decision unreliable. Compare automatic SIFT + RANSAC against the landmark baseline before adding model complexity. This is the simplest candidate supported by the observed geometry and domain gap. Detection reliability still needs labeled validation. No method was implemented or benchmarked in Step 1.

## Evaluation feasibility

No per-photo presence/absence labels were found in the 11 files. JSON and BMP files describe CAD-side IDs and pixel support. The photo changes and apparent empty holes are candidates for human review. The two base groups and three closely related variants cannot establish generalization.

Annotate each visible expected instance per photo as present, absent or unobservable/uncertain, using assembly records where available, and separately mark reference landmarks. Tune on one set and evaluate on independently captured assemblies or sessions. Keep the base and all its derivatives in the same split. With this dataset alone, any scores would be descriptive. Measure registration error in pixels on held-out landmarks. For present/absent decisions, report the confusion matrix, precision, recall, F1, accuracy and the fraction receiving a decision. Report uncertainty and stratify outcomes by part size, visibility and capture condition.

A false positive can arise from a neighboring fastener, a washer or hole resembling a fastener, or a reflection matching an expected edge. A false negative can arise from perspective error, occlusion, weak contrast, alpha transparency, tiny fragmented regions, or a visible component shifted outside its projected search area. Score a CAD-invisible or photographically unobservable part only when independent evidence gives a defensible physical label.

## Reproduction and verification

From the repository workspace, run `python scripts/analyze_dataset.py` or specify `--input data/raw --output reports/dataset_inventory.json`. The scan used Python 3.13.0, Pillow 12.3.0, NumPy 2.5.3 and SciPy 1.18.1, all already available. The script protects the input tree from report writes. The preview was generated locally and removed after review.

| Command or check | Result |
| --- | --- |
| `git status --short` | Reported that the supplied workspace has no Git repository. |
| `rg --files --hidden -g AGENTS.md -g '!**/.git/**'`, `rg --files --hidden data/raw`, `Get-ChildItem -Force -Name`, `Get-ChildItem data/raw -Force -Recurse` | No AGENTS.md was listed. Enumerated the workspace and 11 inputs. |
| `python --version`, `python -m pip show Pillow numpy opencv-python`, `python -c "import scipy; print(scipy.__version__)"` | Confirmed the interpreter and available analysis libraries. The OpenCV package queried was absent. |
| `Get-Content` on both delivered JSONs | Inspected the schemas and differing filename keys. |
| Inline PowerShell here-string piped to `python -` with Pillow/NumPy | Probed image modes and mask channels, generated and inspected a local contact sheet. |
| `New-Item` and `Set-Content` | Created the requested deliverable directories and source/document files. |
| `python scripts/analyze_dataset.py`, `python scripts/analyze_dataset.py --help` | Wrote the inventory and confirmed the CLI options. |
| Inline Python report inspection, then `Remove-Item -LiteralPath dataset-preview.jpg` | Reviewed component, image and variant results and removed the temporary preview. |
| `python scripts/analyze_dataset.py --input data/raw --output reports/dataset_inventory.json`, compared with `Get-FileHash` | Reproduced the report byte for byte. |
| Inline Python check with `pathlib`, `hashlib` and Pillow `getcolors()` | Independently verified file coverage, size, SHA-256, both mask histograms and all 64 component areas. |
| `rg --files scripts docs reports` | Checked the final deliverable paths. |

Deliverables are `scripts/analyze_dataset.py`, `docs/dataset_analysis.md` and `reports/dataset_inventory.json`. All original inputs were read locally. No dependencies or AI models were installed or downloaded.
