"""Experimental reference-assisted anomaly visualization."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


COLORS = {
    "SIGNIFICANT_CHANGE": (220, 38, 38),
    "ALIGNMENT_SENSITIVE_CHANGE": (245, 158, 11),
}


def load_image(path, mode):
    with Image.open(path) as image:
        return np.asarray(image.convert(mode)).copy()


def tint(image, mask, color, opacity=0.4):
    if image.shape[:2] != mask.shape:
        raise ValueError("Mask dimensions differ")

    if not np.any(mask):
        return

    image[mask] = np.rint(
        image[mask].astype(np.float32) * (1-opacity)
        + np.asarray(color, dtype=np.float32) * opacity
    ).astype(np.uint8)


def annotate(cad, photo, stencil, change, records, valid):
    shape = stencil.shape

    if (
        cad.shape[:2] != shape
        or photo.shape[:2] != shape
        or change.shape != shape
        or valid.shape != shape
    ):
        raise ValueError("Input dimensions differ")

    cad_result = cad.copy()
    photo_result = photo.copy()

    tint(
        photo_result,
        change & valid,
        (56, 189, 248),
        0.35
    )

    highlighted = []

    for record in records:
        status = record["anomaly_status"]

        if status not in COLORS:
            continue

        sid = int(record["id"])
        mask = stencil == sid
        color = COLORS[status]

        if not np.any(mask):
            continue

        tint(cad_result, mask, color)

        # Photo overlay represents expected CAD location,
        # not an independently localized physical component.
        # Restrict photo overlays to change-supported
        # connected stencil regions.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8),
            connectivity=8
        )

        supported = np.zeros(shape, dtype=bool)

        for region_id in range(1, count):
            region = labels == region_id
            region_area = int(stats[region_id, cv2.CC_STAT_AREA])

            overlap = int(
                np.count_nonzero(region & change & valid)
            )

            if overlap >= 20 and overlap / region_area >= 0.05:
                supported |= region

        tint(photo_result, supported & valid, color, 0.25)

        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            cad_result, contours, -1, color, 3
        )

        boundary = np.zeros(shape, dtype=np.uint8)

        photo_contours, _ = cv2.findContours(
            supported.astype(np.uint8),
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            boundary, photo_contours, -1, 255, 3
        )

        photo_result[
            (boundary > 0) & supported & valid
        ] = color

        highlighted.append({
            "id": sid,
            "name": record["name"],
            "anomaly_status": status,
            "presence_status": record["presence_status"],
            "location_type": "change_supported_expected_cad_identity",
            "supported_photo_pixels": int(supported.sum()),
            "suppressed_stencil_pixels": int((mask & ~supported).sum())
        })

    # Invalid pixels remain explicitly visible.
    photo_result[~valid] = (217, 70, 239)

    return cad_result, photo_result, highlighted


def make_legend(image, highlighted, heading):
    image = Image.fromarray(image)

    try:
        font = ImageFont.truetype("arial.ttf", 30)
    except OSError:
        font = ImageFont.load_default()

    lines = [
        heading,
        "Experimental reference-assisted inspection",
        "Red: significant visual change",
        "Orange: alignment-sensitive change",
        "Cyan: measured photo differences",
        "Magenta: invalid comparison pixels",
        "CAD projection is provisional identity.",
        "Visual change does not confirm physical absence."
    ]

    for record in highlighted:
        lines.append(
            f"ID {record['id']}: "
            f"{record['name']} | "
            f"{record['anomaly_status']}"
        )

    line_height = 44
    header_height = line_height * len(lines) + 30

    board = Image.new(
        "RGB",
        (image.width, image.height + header_height),
        (24, 24, 27)
    )

    board.paste(image, (0, header_height))

    draw = ImageDraw.Draw(board)

    for index, line in enumerate(lines):
        draw.text(
            (20, 15 + index * line_height),
            line,
            fill="white",
            font=font
        )

    return board


def main():
    parser = argparse.ArgumentParser()

    for name in (
        "cad", "reference", "photo", "stencil",
        "report", "change", "output"
    ):
        parser.add_argument(
            f"--{name}", type=Path, required=True
        )

    args = parser.parse_args()

    cad = load_image(args.cad, "RGB")
    reference = load_image(args.reference, "RGBA")
    target = load_image(args.photo, "RGBA")

    if reference.shape != target.shape:
        raise ValueError("Reference and target differ")

    photo = target[:, :, :3].copy()

    valid = (
        (reference[:, :, 3] == 255)
        & (target[:, :, 3] == 255)
    )

    rgb = load_image(args.stencil, "RGB")

    if np.any(rgb[:, :, 1:]):
        raise ValueError("Invalid stencil encoding")

    stencil = rgb[:, :, 0].copy()

    change = load_image(args.change, "L") > 0

    report = json.loads(
        args.report.read_text(encoding="utf-8")
    )

    variant = report["variants"][0]

    if variant["filename"] != args.photo.name:
        raise ValueError("Report and photo mismatch")

    if int(change.sum()) != report["input_validation"]["changed_pixels"]:
        raise ValueError("Change mask and report mismatch")

    if np.any(change & ~valid):
        raise ValueError("Change mask contains invalid pixels")

    cad_result, photo_result, highlighted = annotate(
        cad,
        photo,
        stencil,
        change,
        variant["components"],
        valid
    )

    args.output.mkdir(parents=True, exist_ok=True)

    Image.fromarray(cad_result).save(
        args.output / "annotated_cad.png"
    )

    Image.fromarray(photo_result).save(
        args.output / "annotated_photo.png"
    )

    make_legend(
        cad_result,
        highlighted,
        "CAD - affected expected components"
    ).save(args.output / "cad_legend.png")

    make_legend(
        photo_result,
        highlighted,
        "Photo - measured change and expected locations"
    ).save(args.output / "photo_legend.png")

    manifest = {
        "experimental": True,
        "filename": args.photo.name,
        "physical_absence_verified": False,
        "cad_alignment": "provisional_identity",
        "highlighted_components": highlighted,
        "invalid_pixels": int((~valid).sum()),
        "changed_pixels": int(change.sum())
    }

    (args.output / "visualization_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    print("Photo:", args.photo.name)
    print("Highlighted components:", len(highlighted))
    print("IDs:", [row["id"] for row in highlighted])
    print("Invalid pixels:", int((~valid).sum()))
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
