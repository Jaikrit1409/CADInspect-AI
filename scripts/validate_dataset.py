"""Validate the configured CADInspect dataset and optionally write a JSON report."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.dataset import Dataset
from cadinspect.schemas import DatasetValidationResult


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/dataset_manifest.json"))
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    dataset = None
    try:
        dataset = Dataset.from_manifest(args.manifest, args.dataset_root)
        result = dataset.validate()
    except ValueError as error:
        result = DatasetValidationResult(errors=[str(error)])

    if args.output is not None:
        try:
            output = args.output.resolve()
            root = (dataset.manifest.root if dataset else
                    (args.dataset_root or Path("data/raw")).resolve())
            if output.is_relative_to(root) or output.is_relative_to(Path("data/raw").resolve()):
                raise ValueError("report must be outside the dataset root")
            if output == args.manifest.resolve():
                raise ValueError("report must not overwrite the manifest")
            output.parent.mkdir(parents=True, exist_ok=True)
            report = {"ok": result.ok, **asdict(result)}
            output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        except (OSError, ValueError) as error:
            result.errors.append(f"JSON report: {error}")

    print(f"Assemblies: {len(result.assemblies)} | photo variants: {len(result.variants)}")
    for assembly in result.assemblies:
        listed = len(assembly.components)
        visible_ids = sum(
            part.stencil_value in assembly.mask_pixel_counts for part in assembly.components
        )
        print(f"  {assembly.id}: {listed} listed, {visible_ids} visible in mask, "
              f"{len(assembly.zero_area_ids)} zero-area")
    samples = result.assemblies + result.variants
    errors = result.errors + [f"{item.id}: {text}" for item in samples for text in item.errors]
    warnings = [f"{item.id}: {text}" for item in samples for text in item.warnings]
    print(f"Errors ({len(errors)})")
    for error in errors:
        print(f"  {error}")
    print(f"Warnings ({len(warnings)})")
    for warning in warnings:
        print(f"  {warning}")
    print("Validation passed." if result.ok else "Validation failed.")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
