"""Inventory CAD inspection inputs and validate component masks without editing inputs."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


SUFFIXES = {
    "real": "_Real.jpeg",
    "cad": "_CAD.png",
    "mask": "_Mask.png",
    "mapping": "_PartNamesToPixelMap.json",
}
DELIVERED_NAMES = {
    "BG_00.png": "real",
    "FG_00.png": "cad",
    "Mask_00_00.bmp": "mask",
    "0000.json": "mapping",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Repeated JSON key: {key}")
        result[key] = value
    return result


def bounds(xs, ys):
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def inspect_file(path):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    record = {"bytes": path.stat().st_size, "sha256": digest}
    try:
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                pixels = np.asarray(image)
                corners = [(0, 0), (image.width - 1, 0),
                           (0, image.height - 1), (image.width - 1, image.height - 1)]
                record["image"] = {
                    "width": image.width, "height": image.height,
                    "aspect_ratio": image.width / image.height,
                    "format": image.format, "mode": image.mode,
                    "channels": image.getbands(), "dtype": str(pixels.dtype),
                    "corner_pixels_tl_tr_bl_br": [image.getpixel(p) for p in corners],
                }
                if "A" in image.getbands():
                    record["image"]["alpha_range"] = image.getchannel("A").getextrema()
        elif path.suffix.lower() == ".json":
            record["json"] = json.loads(path.read_text(encoding="utf-8-sig"),
                                        object_pairs_hook=unique_object)
    except (OSError, UnicodeError, ValueError, SyntaxError) as error:
        record["error"] = str(error)
    return record


def mask_labels(path):
    with Image.open(path) as image:
        pixels = np.asarray(image)
        if image.mode == "P":
            if image.info.get("transparency") is None:
                return pixels, "palette index"
            return pixels, "palette index (with transparency)"
        if pixels.ndim == 2:
            return pixels, "scalar"
        if image.mode in ("RGB", "RGBA"):
            rgb = pixels[:, :, :3]
            if image.mode == "RGBA" and np.any(pixels[:, :, 3] != 255):
                raise ValueError("Mask has non-opaque alpha; label encoding is ambiguous")
            if not np.any(rgb[:, :, 1:]):
                return rgb[:, :, 0], "red channel; green and blue are zero"
            if np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and np.array_equal(
                rgb[:, :, 1], rgb[:, :, 2]
            ):
                return rgb[:, :, 0], "replicated grayscale"
    raise ValueError("Unsupported mask encoding; expected integer labels")


def component_stats(labels, value, small_limit):
    ys, xs = np.nonzero(labels == value)
    area = int(xs.size)
    row = {"area_px": area, "image_fraction": area / labels.size,
           "bbox_xyxy_exclusive": None, "centroid_xy": None,
           "regions_8_connected": 0, "largest_region_px": 0,
           "extremely_small": 0 < area < small_limit}
    if area:
        x0, y0, x1, y1 = bounds(xs, ys)
        regions, count = ndimage.label(labels[y0:y1, x0:x1] == value,
                                       structure=np.ones((3, 3), dtype=bool))
        areas = np.bincount(regions.ravel())[1:]
        row.update(bbox_xyxy_exclusive=[x0, y0, x1, y1],
                   centroid_xy=[float(xs.mean()), float(ys.mean())],
                   regions_8_connected=count, largest_region_px=int(areas.max()))
    return row


def duplicate_values(values):
    return sorted(value for value, count in Counter(values).items() if count > 1)


def validate_mask(mask_path, mapping, small_limit):
    labels, encoding = mask_labels(mask_path)
    values, counts = np.unique(labels, return_counts=True)
    histogram = dict(zip(map(int, values), map(int, counts)))
    corners = labels[np.ix_([0, -1], [0, -1])]
    result = {"encoding": encoding, "value_pixel_counts": histogram,
              "corner_values": corners.ravel().tolist(), "components": []}
    if not isinstance(mapping, dict) or len(mapping) != 1:
        result["mapping_error"] = "Expected one mask filename key"
        return result
    key, rows = next(iter(mapping.items()))
    result.update(json_mask_key=key, json_mask_key_matches_filename=key == mask_path.name)
    if not isinstance(rows, list):
        result["mapping_error"] = "Expected an array of component records"
        return result

    max_label = 1 if labels.dtype == np.bool_ else np.iinfo(labels.dtype).max
    invalid = []
    for index, row in enumerate(rows):
        if (not isinstance(row, dict) or set(row) != {"NodeId", "Name", "StencilValue"}
                or type(row["NodeId"]) is not int or row["NodeId"] < 0
                or not isinstance(row["Name"], str) or not row["Name"].strip()
                or type(row["StencilValue"]) is not int
                or not 0 <= row["StencilValue"] <= max_label):
            invalid.append(index)
            continue
        result["components"].append({**row, **component_stats(
            labels, row["StencilValue"], small_limit)})
    parts = result["components"]
    stencils = {part["StencilValue"] for part in parts}
    background = [0] if np.all(corners == 0) and 0 not in stencils else []
    unmapped = sorted(set(histogram) - stencils)
    result.update(
        mapping_entry_count=len(rows), valid_mapping_count=len(parts),
        invalid_mapping_row_indices=invalid,
        duplicate_names=duplicate_values(p["Name"] for p in parts),
        duplicate_stencil_values=duplicate_values(p["StencilValue"] for p in parts),
        duplicate_node_ids=duplicate_values(p["NodeId"] for p in parts),
        mapped_values_missing_from_mask=sorted(stencils - set(histogram)),
        visible_component_count=sum(p["area_px"] > 0 for p in parts),
        inferred_background_values=background, unmapped_values=unmapped,
        unmapped_pixel_count=sum(histogram[v] for v in unmapped),
        unmapped_nonbackground_values=sorted(set(unmapped) - set(background)),
        disconnected_component_count=sum(p["regions_8_connected"] > 1 for p in parts),
        extremely_small_component_count=sum(p["extremely_small"] for p in parts),
        pixel_overlaps_possible=False,
    )
    return result


def compare_photos(root, original, variants):
    with Image.open(root / original) as image:
        baseline = np.asarray(image.convert("RGB"))
    comparisons = {}
    for path in variants:
        with Image.open(root / path) as image:
            if image.size != baseline.shape[:2][::-1]:
                comparisons[path] = {"same_dimensions": False}
                continue
            difference = np.max(np.abs(
                baseline.astype(np.int16) - np.asarray(image.convert("RGB"))), axis=2)
        summary = {"same_dimensions": True}
        for threshold in (0, 20):
            ys, xs = np.nonzero(difference > threshold)
            summary[str(threshold)] = {
                "changed_pixels": int(xs.size),
                "bbox_xyxy_exclusive": bounds(xs, ys) if xs.size else None,
            }
        comparisons[path] = summary
    return comparisons


def inventory(root, small_limit):
    files = {}
    digests = defaultdict(list)
    groups = defaultdict(lambda: defaultdict(list))
    variants = defaultdict(list)
    matched = set()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        name = path.relative_to(root).as_posix()
        folder = path.parent.relative_to(root).as_posix()
        files[name] = inspect_file(path)
        digests[files[name]["sha256"]].append(name)
        for role, suffix in SUFFIXES.items():
            if path.name.lower().endswith(suffix.lower()):
                prefix = path.name[:-len(suffix)]
                groups[("expected_suffixes", folder, prefix)][role].append(name)
                matched.add(name)
                break
        else:
            if path.name in DELIVERED_NAMES:
                role = DELIVERED_NAMES[path.name]
                groups[("delivered_names", folder, "00")][role].append(name)
                matched.add(name)
            elif path.name.startswith("BG_00_TestImage") and path.suffix.lower() == ".png":
                variants[folder].append(name)

    samples = []
    associated = set(matched)
    for (convention, folder, prefix), roles in sorted(groups.items()):
        missing = sorted(set(SUFFIXES) - set(roles))
        duplicates = sorted(role for role in roles if len(roles[role]) > 1)
        unreadable = [name for paths in roles.values() for name in paths if "error" in files[name]]
        sample = {"convention": convention, "directory": folder, "prefix": prefix,
                  "roles": dict(roles), "missing_roles": missing, "duplicate_roles": duplicates,
                  "unreadable_files": unreadable, "file_complete": not (missing or duplicates),
                  "readable_complete": not (missing or duplicates or unreadable)}
        samples.append(sample)
        if len(roles.get("mask", [])) == len(roles.get("mapping", [])) == 1:
            mask, mapping = roles["mask"][0], roles["mapping"][0]
            if "image" in files[mask] and "json" in files[mapping]:
                try:
                    sample["mask_analysis"] = validate_mask(
                        root / mask, files[mapping]["json"], small_limit)
                except ValueError as error:
                    sample["mask_analysis"] = {"error": str(error)}
        dimensions = {
            role: [files[name]["image"][field] for field in ("width", "height")]
            for role, paths in roles.items() if len(paths) == 1
            for name in paths if "image" in files[name]
        }
        sample["image_dimensions"] = dimensions
        if {"real", "cad", "mask"} <= dimensions.keys():
            sample["all_image_dimensions_equal"] = (
                dimensions["real"] == dimensions["cad"] == dimensions["mask"])
        if convention == "delivered_names" and len(roles.get("real", [])) == 1:
            photos = variants[folder]
            sample["photo_only_variants"] = photos
            associated.update(photos)
            real = roles["real"][0]
            if "image" in files[real]:
                sample["photo_differences_from_base"] = compare_photos(
                    root, real, [photo for photo in photos if "image" in files[photo]])

    return {
        "file_count": len(files), "total_bytes": sum(record["bytes"] for record in files.values()),
        "file_counts_by_extension": dict(Counter(Path(name).suffix.lower() for name in files)),
        "sample_group_count": len(samples),
        "complete_expected_suffix_groups": sum(
            s["file_complete"] and s["convention"] == "expected_suffixes" for s in samples),
        "complete_delivered_name_groups": sum(
            s["file_complete"] and s["convention"] == "delivered_names" for s in samples),
        "incomplete_group_count": sum(not s["file_complete"] for s in samples),
        "unmatched_expected_suffix_files": sorted(
            set(files) - {p for s in samples if s["convention"] == "expected_suffixes"
                          for paths in s["roles"].values() for p in paths}),
        "unmatched_files_after_grouping": sorted(set(files) - associated),
        "duplicate_content_groups": [paths for paths in digests.values() if len(paths) > 1],
        "unreadable_files": sorted(name for name, record in files.items() if "error" in record),
        "extremely_small_area_threshold_exclusive_px": small_limit,
        "samples": samples, "files": files,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("reports/dataset_inventory.json"))
    parser.add_argument("--small-area", type=int, default=100,
                        help="Flag nonzero areas strictly below this pixel count.")
    args = parser.parse_args()
    if not args.input.is_dir():
        parser.error(f"Input directory does not exist: {args.input}")
    if args.output.resolve().is_relative_to(args.input.resolve()):
        parser.error("Output must be outside the input dataset")
    if args.small_area < 1:
        parser.error("--small-area must be positive")
    report = inventory(args.input, args.small_area)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Inventoried {report['file_count']} files, {report['total_bytes']:,} bytes, "
          f"and {report['sample_group_count']} candidate groups. Wrote {args.output}")


if __name__ == "__main__":
    main()
