# Inspection reporting

Step 9 assembles machine-readable reports from the frozen Step 7D.3 inspection, the complete Step 8 visualization manifest, and the dataset manifest. The reporting command runs in the core Python environment and reads saved evidence without inference.

## Generate reports

```powershell
.\.venv\Scripts\python.exe scripts/generate_inspection_reports.py
.\.venv\Scripts\python.exe scripts/generate_inspection_reports.py --output-dir outputs/step9_review
```

The default inputs are `outputs/step7d/hybrid_corrected/inspection.json`, `outputs/step8/visualization_manifest.json`, and `configs/dataset_manifest.json`. Use `--help` for overrides. Relative input and output arguments resolve from the project workspace. The command requires the full Step 8 manifest and reconciles its case inventory, component counts, status counts, input SHA-256, and image artifacts before writing reports. The source and visualization references use workspace-relative paths when possible. Case report links and report artifact paths are relative to the report output directory.

## Report schema

[Inspection report schema version 1](../configs/inspection_report_schema.json) defines an individual case report in JSON Schema Draft 2020-12. Each report identifies its case and references the source CAD, photograph, stencil, and component mapping. It records native image dimensions, a total, all four status counts, the conclusion, the referenced Step 8 PNGs, the hashed input manifests, and known limitations.

Each component includes its ID, name, mapping Node ID where available, stencil value, family, final status, and decision rationale. Expected geometry includes the original CAD stencil metadata, saved photograph projection, and initialized site when supplied. The CAD stencil's original `mask_path` is dataset-relative. The projected mask path in the report is workspace-relative. Photo coordinates are native pixels and bounding box maxima are exclusive. Observed geometry is a saved, tentative structural candidate center when one exists. Saved diagnostic contours stay in their original evidence fields and coordinate systems. The localization block keeps guarded localization ambiguity and classical match ambiguity separately, with the saved alternatives. Occupancy, identity, image validity, and per-component evidence provenance retain the values from the input. Unavailable optional measurements use JSON `null`.

## Conclusion rules

All configured component records are treated as required because the dataset inventory has no optional-component flag.

| Conclusion | Rule |
| --- | --- |
| `PASS` | Every required component is confirmed `PRESENT`. |
| `FAIL` | At least one required component is confirmed `ABSENT`. This takes precedence over unresolved records. |
| `INCONCLUSIVE` | No absence is confirmed and at least one required component is unresolved. Both `UNCERTAIN` and `NOT_ASSESSABLE` block a pass. |

The report lists confirmed missing, uncertain, and not-assessable components separately. An empty confirmed-missing list means zero confirmed absences. A zero-area stencil can leave a required component unassessable. The current five cases are all `INCONCLUSIVE`, with 138 `UNCERTAIN`, 22 `NOT_ASSESSABLE`, and zero definitive decisions. Definitive scenarios in the regression suite are synthetic fixtures.

## Similarity and limitations

The frozen classical matches preserve local edge, structural, and orientation similarity values where measured, along with the original match score and provenance. The experimental reference-assisted evidence retains its peer comparison metrics and source context. These values describe local comparisons with distinct methods and scopes. They provide no reliable case-wide or dataset-wide similarity, so `overall_similarity` is `null` throughout. A structural candidate remains tentative and the report cannot establish physical occlusion, component identity beyond the saved evidence, or independently measured detection accuracy.

## Output structure

```text
outputs/step9/
  cases/
    <case_id>.json
  dataset_report.json
  report_manifest.json
  inspection_summary.md
```

The dataset report reconciles totals and links to all cases and the contact sheet. The report manifest records input and schema digests and the size and SHA-256 of each other report file. It excludes itself from the artifact hash list. Repeated runs with the same inputs produce identical report files. Elapsed time, process peak memory, and total output size are printed to the terminal.
