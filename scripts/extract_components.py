"""Export native CAD component references and optional visualization PNGs."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path, PureWindowsPath
import re
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.components import ComponentReference, CropPadding, extract_components
from cadinspect.dataset import Dataset
from cadinspect.schemas import AssemblySample
from cadinspect.visualization import (
    cad_preview, component_color, contact_sheet, contact_tile, draw_box, draw_contours, mask_preview,
)


def write_artifact(path: Path, contents: Image.Image | dict) -> int:
    """Replace a single artifact only after it has been written successfully."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        if isinstance(contents, Image.Image):
            contents.save(staged, format="PNG")
        else:
            staged.write_text(json.dumps(contents, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        size = staged.stat().st_size
        staged.replace(path)
        return size
    finally:
        staged.unlink(missing_ok=True)


def component_metadata(reference: ComponentReference) -> dict:
    part = reference.definition
    return {
        "assembly_id": reference.assembly_id,
        **asdict(part),
        "image_size_wh": reference.image_size_wh,
        "area_px": reference.area_px,
        "bbox_xyxy_exclusive": reference.bbox_xyxy_exclusive,
        "centroid_xy": reference.centroid_xy,
        "region_count": reference.region_count,
        "regions": [asdict(region) for region in reference.regions],
        "crop_origin_xy": reference.crop_origin_xy,
        "crop_size_wh": reference.mask_crop.shape[::-1] if reference.mask_crop is not None else None,
        "inspection_status": reference.inspection_status,
        "warnings": reference.warnings,
        "display_color_rgb": component_color(part.stencil_value),
        "artifacts": {},
    }


def export_assembly(
    dataset: Dataset, sample: AssemblySample, folder: Path, padding: CropPadding, *,
    visualizations: bool, max_side: int, labels: bool,
) -> tuple[int, int, int, int]:
    parts = dataset.load_components(sample)
    cad, _ = dataset.load_sample_image(sample, "cad")
    stencil, _ = dataset.load_sample_image(sample, "mask")
    references = extract_components(sample.id, cad, stencil, parts, padding)
    folder.mkdir(parents=True, exist_ok=True)
    count = size = visible = 0

    def write(name: str, contents: Image.Image | dict) -> None:
        nonlocal count, size
        size += write_artifact(folder / name, contents)
        count += 1

    rows = []
    tiles = []
    if visualizations:
        contours = cad_preview(cad, max_side)
        boxes = contours.copy()
    for reference in references:
        row = component_metadata(reference)
        rows.append(row)
        if reference.mask_crop is None:
            continue
        visible += 1
        prefix = f"stencil_{reference.definition.stencil_value:03d}"
        artifacts = {
            "cad_context": f"{prefix}_cad.png",
            "cad_component_only": f"{prefix}_component.png",
            "binary_mask": f"{prefix}_mask.png",
        }
        row["artifacts"] = artifacts
        write(artifacts["cad_context"], Image.fromarray(reference.cad_crop))
        write(artifacts["cad_component_only"], Image.fromarray(reference.component_pixels()))
        write(artifacts["binary_mask"], Image.fromarray(reference.mask_crop))
        if visualizations:
            draw_contours(contours, reference)
            draw_box(boxes, reference, labels=labels)
            tiles.append(contact_tile(reference))
        del reference
    if visualizations:
        write("component_contours.png", contours)
        write("component_boxes.png", boxes)
        write("component_mask_preview.png", mask_preview(stencil, max_side))
        sheet = contact_sheet(tiles)
        sheet.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        write("component_contact_sheet.png", sheet)
    write("components.json", {
        "assembly_id": sample.id, "bounds": "xyxy, exclusive maxima", "connectivity": 8,
        "image_size_wh": cad.shape[1::-1], "padding": asdict(padding), "components": rows,
    })
    return len(rows), visible, count, size


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/dataset_manifest.json"))
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--assembly", default="all", help="Assembly ID or all (default)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/components"))
    parser.add_argument("--padding-pixels", type=int, default=8)
    parser.add_argument("--padding-fraction", type=float, default=0)
    parser.add_argument("--visualization-max-side", type=int, default=1600)
    parser.add_argument("--labels", action="store_true", help="Label bounding boxes with stencil IDs")
    parser.add_argument("--no-visualizations", action="store_true")
    args = parser.parse_args(argv)

    start = perf_counter()
    try:
        padding = CropPadding(args.padding_pixels, args.padding_fraction)
        if args.visualization_max_side < 1:
            raise ValueError("Visualization maximum side must be positive")
        dataset = Dataset.from_manifest(args.manifest, args.dataset_root)
        assemblies = [sample for sample in dataset.manifest.assemblies
                      if args.assembly == "all" or sample.id == args.assembly]
        if not assemblies:
            raise ValueError(f"Unknown assembly: {args.assembly}")
        output = args.output_dir.resolve()
        protected = dataset.manifest.root, Path("data/raw").resolve()
        folders = []
        for sample in assemblies:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", sample.id) or PureWindowsPath(sample.id).is_reserved():
                raise ValueError(f"Unsafe assembly identifier for output: {sample.id!r}")
            folder = (output / sample.id).resolve()
            if folder.parent != output or any(folder.is_relative_to(root) for root in protected):
                raise ValueError(f"Output must be inside the requested directory and outside raw data: {folder}")
            folders.append(folder)
        if len(set(folders)) != len(folders):
            raise ValueError("Assembly IDs resolve to the same output directory")
        for sample, folder in zip(assemblies, folders, strict=True):
            iteration = perf_counter()
            listed, visible, count, size = export_assembly(
                dataset, sample, folder, padding, visualizations=not args.no_visualizations,
                max_side=args.visualization_max_side, labels=args.labels,
            )
            print(f"{sample.id}: {listed} listed, {visible} visible, {listed - visible} zero-area | "
                  f"{count} artifacts, {size:,} bytes | {perf_counter() - iteration:.3f} s")
        print(f"Total elapsed: {perf_counter() - start:.3f} s")
        return 0
    except (ValueError, OSError) as error:
        print(f"Extraction failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
