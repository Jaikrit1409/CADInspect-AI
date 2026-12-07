"""Standalone experimental reference-assisted inspection."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.reference_anomaly import build_report


def load_image(path, mode):
    with Image.open(path) as image:
        return np.asarray(image.convert(mode)).copy()


def inspect(reference_path, target_path, stencil_path, mapping_path):
    reference = load_image(reference_path, "RGBA")
    target = load_image(target_path, "RGBA")
    rgb = load_image(stencil_path, "RGB")

    if reference.shape != target.shape:
        raise ValueError("Photo dimensions differ")

    if rgb.shape[:2] != reference.shape[:2]:
        raise ValueError("Stencil dimensions differ")

    if np.any(rgb[:, :, 1:]):
        raise ValueError("Invalid stencil encoding")

    stencil = rgb[:, :, 0].copy()
    del rgb

    mapping = json.loads(
        mapping_path.read_text(encoding="utf-8-sig")
    )

    groups = [
        value for value in mapping.values()
        if isinstance(value, list)
    ]

    if len(groups) != 1:
        raise ValueError("Unexpected mapping groups")

    components = groups[0]

    names = {
        int(c["StencilValue"]): c["Name"]
        for c in components
    }

    if len(names) != len(components):
        raise ValueError("Duplicate stencil IDs")

    if any(sid < 1 or sid > 255 for sid in names):
        raise ValueError("Invalid stencil ID")

    unknown = set(np.unique(stencil)) - set(names) - {0}

    if unknown:
        raise ValueError(f"Unknown stencil IDs: {unknown}")

    valid = (
        (reference[:, :, 3] == 255)
        & (target[:, :, 3] == 255)
    )

    valid_count = int(valid.sum())

    if valid_count == 0:
        raise ValueError("No valid comparison pixels")

    difference = np.zeros(stencil.shape, dtype=np.uint8)

    for channel in range(3):
        delta = np.abs(
            reference[:, :, channel].astype(np.int16)
            - target[:, :, channel].astype(np.int16)
        ).astype(np.uint8)

        np.maximum(difference, delta, out=difference)

    exact_fraction = float(
        np.count_nonzero(valid & (difference == 0))
        / valid_count
    )

    # Conservative development guard for edited variants.
    # This is not a general image registration algorithm.
    if exact_fraction < 0.95:
        raise ValueError(
            "Insufficient exact pixel correspondence. "
            "Reference alignment must be verified separately."
        )

    change = valid & (difference > 20)

    cy, cx = np.where(change)
    iy, ix = np.where(~valid)

    height, width = stencil.shape

    areas = np.bincount(
        stencil.ravel(), minlength=256
    )

    offsets = sorted({
        (dx, dy)
        for scale in (5, 10, 20)
        for dx in (-2*scale, -scale, 0, scale, 2*scale)
        for dy in (-2*scale, -scale, 0, scale, 2*scale)
    })

    trials = []

    for dx, dy in offsets:
        sx, sy = cx - dx, cy - dy

        inside = (
            (sx >= 0) & (sx < width)
            & (sy >= 0) & (sy < height)
        )

        counts = np.bincount(
            stencil[sy[inside], sx[inside]],
            minlength=256
        )

        x0, x1 = max(0, -dx), min(width, width-dx)
        y0, y1 = max(0, -dy), min(height, height-dy)

        retained = np.bincount(
            stencil[y0:y1, x0:x1].ravel(),
            minlength=256
        )

        ax, ay = ix-dx, iy-dy

        inside_invalid = (
            (ax >= 0) & (ax < width)
            & (ay >= 0) & (ay < height)
        )

        invalid_counts = np.bincount(
            stencil[
                ay[inside_invalid],
                ax[inside_invalid]
            ],
            minlength=256
        )

        valid_areas = retained - invalid_counts

        rows = []

        for sid, name in names.items():
            area = int(valid_areas[sid])
            overlap = int(counts[sid])

            if not 0 <= overlap <= area:
                raise ValueError("Invalid overlap accounting")

            rows.append({
                "id": sid,
                "name": name,
                "valid_area": area,
                "changed_pixels": overlap,
                "coverage_pct": (
                    100 * overlap / area if area else None
                )
            })

        trials.append({
            "dx": dx,
            "dy": dy,
            "components": rows
        })

    summaries = []

    for sid, name in names.items():
        observations = [
            next(
                row for row in trial["components"]
                if row["id"] == sid
            )
            for trial in trials
        ]

        coverage = [
            row["coverage_pct"]
            for row in observations
            if row["coverage_pct"] is not None
        ]

        overlaps = [
            row["changed_pixels"] for row in observations
        ]

        identity = next(
            row
            for trial, row in zip(trials, observations)
            if trial["dx"] == 0 and trial["dy"] == 0
        )

        summaries.append({
            "id": sid,
            "name": name,
            "original_stencil_area": int(areas[sid]),
            "identity_coverage_pct": identity["coverage_pct"],
            "identity_changed_pixels": identity["changed_pixels"],
            "min_coverage_pct": min(coverage) if coverage else None,
            "median_coverage_pct": (
                float(np.median(coverage)) if coverage else None
            ),
            "max_coverage_pct": max(coverage) if coverage else None,
            "min_changed_pixels": min(overlaps),
            "max_changed_pixels": max(overlaps),
            "trials_with_overlap": sum(v > 0 for v in overlaps)
        })

    summaries.sort(
        key=lambda row: row["identity_changed_pixels"],
        reverse=True
    )

    report = build_report({
        "variants": [{
            "filename": target_path.name,
            "component_summaries": summaries,
            "trials": trials
        }]
    })

    report["input_validation"] = {
        "width": width,
        "height": height,
        "valid_pixels": valid_count,
        "invalid_pixels": int(valid.size-valid_count),
        "exact_match_fraction": exact_fraction,
        "changed_pixels": int(change.sum()),
        "pixel_difference_threshold": 20,
        "minimum_exact_match_fraction": 0.95,
        "photo_alignment": "identity_development_guard",
        "cad_alignment": "provisional_identity",
        "translation_trials": len(offsets)
    }

    return report, change


def main():
    parser = argparse.ArgumentParser()

    for name in (
        "reference", "target", "stencil", "mapping", "output"
    ):
        parser.add_argument(
            f"--{name}", type=Path, required=True
        )

    args = parser.parse_args()
    start = time.perf_counter()

    report, change = inspect(
        args.reference,
        args.target,
        args.stencil,
        args.mapping
    )

    args.output.mkdir(parents=True, exist_ok=True)

    Image.fromarray(
        change.astype(np.uint8)*255
    ).save(args.output / "change_mask.png")

    report["runtime_seconds"] = round(
        time.perf_counter()-start, 3
    )

    destination = args.output / "inspection.json"

    destination.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    print(json.dumps(report["input_validation"], indent=2))
    print("Counts:", report["variants"][0]["anomaly_counts"])
    print("Runtime:", report["runtime_seconds"])
    print("Saved:", destination)


if __name__ == "__main__":
    main()
