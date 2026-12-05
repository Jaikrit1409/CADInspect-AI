"""Build a prediction-blind review package from native CV and raw evidence."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.ai_inputs import BACKGROUND, INVALID, TARGET, fit_native
from cadinspect.change_detection import compare_photos
from cadinspect.config import read_json, resolve_input
from cadinspect.dataset import Dataset
from cadinspect.features import grayscale, normalized_similarity
from cadinspect.image_io import write_artifact
from cadinspect.registration import alpha_valid
from scripts.inspect_components_ai import load_index, stable_id


EXTRAS = (("AI_sample_CAD", 24), ("AI_sample_CAD", 25), ("AI_sample_CAD", 7),
          ("TestCase2", 30), ("TestCase2", 32), ("AI_sample_CAD__TestImage", 10))
LABELS = ("PRESENT", "ABSENT", "UNCERTAIN", "NOT_ASSESSABLE")


def copy_asset(output, relative, source):
    path = resolve_input(output, Path(relative))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(source.read_bytes()).digest():
        shutil.copyfile(source, path)
    return relative


def panel(image, size, enlarge=False):
    tile = fit_native(image.convert("RGB"), max(size))
    tile.thumbnail(size)
    if enlarge and tile.size == image.size:
        factor = min(3, size[0]/tile.width, size[1]/tile.height)
        if factor > 1:
            tile = tile.resize(tuple(round(n*factor) for n in tile.size), Image.Resampling.NEAREST)
    return tile


def paste_panel(canvas, rect, image, title, enlarge=False):
    x, y, width, height = rect
    tile = panel(image, (width, height-29), enlarge=enlarge)
    canvas.paste(tile, (x+(width-tile.width)//2, y+28+(height-29-tile.height)//2))
    ImageDraw.Draw(canvas).text((x+4, y+4), title, fill="white", font=ImageFont.load_default(size=16))


def preview(cad, photo, mask, bbox, validity):
    left = fit_native(Image.fromarray(cad).convert("RGB"), 720)
    right = fit_native(Image.fromarray(photo).convert("RGB"), 720)
    ids = cv2.resize(mask.astype(np.uint8)*255, left.size, interpolation=cv2.INTER_AREA) > 0
    outside = cv2.dilate(ids.astype(np.uint8), np.ones((3,3), np.uint8)) != 0
    pix = np.asarray(left).copy()
    pix[outside & ~ids] = TARGET
    pix[ids] = (.45*np.asarray(TARGET) + .55*pix[ids]).astype(np.uint8)
    left = Image.fromarray(pix)
    rgb = np.asarray(right).copy()
    invalid = cv2.resize((~validity).astype(np.uint8)*255, right.size,
                         interpolation=cv2.INTER_AREA) > 0
    rgb[invalid] = INVALID
    right = Image.fromarray(rgb)
    height, width = photo.shape[:2]
    x0, y0, x1, y1 = bbox
    ImageDraw.Draw(right).rectangle((x0*right.width//width, y0*right.height//height,
                                     (x1-1)*right.width//width, (y1-1)*right.height//height),
                                    outline=TARGET, width=2)
    return left, right


def read_image(path):
    with Image.open(path) as image:
        return image.copy()


def marked_crops(output, assets, row, cad_mask):
    cad = read_image(output/assets["cad_reference"]).convert("RGB")
    photo = read_image(output/assets["real_context"]).convert("RGB")
    valid = read_image(output/assets["valid_alpha"]).convert("1")
    rgb = np.asarray(photo).copy()
    rgb[~np.asarray(valid)] = INVALID
    photo = Image.fromarray(rgb)
    x, y, _, _ = row["search_bbox"]
    x0, y0, x1, y1 = row["expected_bbox"]
    ImageDraw.Draw(photo).rectangle((x0-x, y0-y, x1-x-1, y1-y-1), outline=TARGET)
    ox, oy = row["cad_crop_origin_xy"]
    mask = cad_mask[oy:oy+cad.height, ox:ox+cad.width]
    rgb = np.asarray(cad).copy()
    rgb[mask] = (.32*np.asarray(TARGET) + .68*rgb[mask]).astype(np.uint8)
    return Image.fromarray(rgb), photo


def evidence_for(row, validity, gradient_valid, change, first_edges, next_edges, first_gray, next_gray, expected):
    x0, y0, x1, y1 = row["expected_bbox"]
    window = np.s_[y0:y1, x0:x1]
    support = expected & validity[window]
    n = int(support.sum())
    if not n:
        return {"valid_pixels": 0, "masked_gradient_similarity": None}
    grad_support = expected & gradient_valid[window]
    a = first_edges[window][grad_support]
    b = next_edges[window][grad_support]
    delta = np.abs(first_gray[window][support].astype(float)-next_gray[window][support])
    edge_changed = int(np.count_nonzero(change.edge_changes[window] & support))
    changed = int(np.count_nonzero(change.changes[window] & support))
    return {"valid_pixels": n, "invalid_pixels": int(expected.sum())-n,
            "masked_gradient_similarity": normalized_similarity(a, b),
            "gradient_valid_pixels": int(grad_support.sum()),
            "masked_mean_absolute_gray_difference": float(delta.mean()),
            "localized_change_pixels": changed, "localized_change_fraction": changed/n,
            "edge_change_pixels": edge_changed}


def gradient(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return cv2.magnitude(gx, gy)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/step7a/independent_review"))
    parser.add_argument("--manifest", type=Path, default=Path("configs/dataset_manifest.json"))
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--cv-dir", type=Path, default=Path("outputs/inspection_cv"))
    parser.add_argument("--pilot-plan", type=Path, default=Path("configs/ai_pilot.json"))
    args = parser.parse_args()
    cv2.setNumThreads(4)
    output = args.output.resolve()
    dataset = Dataset.from_manifest(args.manifest, args.dataset_root)
    if not output.is_relative_to(Path("outputs").resolve()) or output.is_relative_to(dataset.manifest.root):
        parser.error("Place the review package under outputs/ and outside the dataset")
    index = load_index(dataset, args.cv_dir.resolve())
    pilot = read_json(args.pilot_plan)["selection"]
    selected = [(row["photo"], row["stencil"]) for row in pilot] + list(EXTRAS)
    if len(set(selected)) != len(selected) or not 16 <= len(selected) <= 24:
        raise ValueError("Expected 16 to 24 unique review cases")
    output.mkdir(parents=True, exist_ok=True)
    records, comparisons, tiles = {}, [], {}
    for assembly in dataset.manifest.assemblies:
        cad, _ = dataset.load_sample_image(assembly, "cad")
        mask, _ = dataset.load_sample_image(assembly, "mask")
        baseline, _ = dataset.load_sample_image(assembly, "real")
        base_valid = alpha_valid(baseline)
        if base_valid is None:
            base_valid = np.ones(baseline.shape[:2], dtype=bool)
        base_gray = grayscale(baseline)
        base_grad = gradient(base_gray)
        cad_file = copy_asset(output, f"full/{assembly.id}_cad.png",
                              dataset.manifest.root / assembly.cad)
        cases = [(assembly.id, None)] + [(f"{assembly.id}__{v.id}", v)
                 for v in dataset.manifest.variants if v.assembly_id == assembly.id]
        for photo_id, variant in cases:
            stencils = [s for p, s in selected if p == photo_id]
            if not stencils:
                continue
            current = dataset.load_variant_image(variant)[0] if variant else baseline
            valid = alpha_valid(current)
            if valid is None:
                valid = np.ones(current.shape[:2], dtype=bool)
            photo_file = copy_asset(output, f"full/{photo_id}_real.png",
                dataset.manifest.root / (variant.photo if variant else assembly.real))
            change = None
            if variant:
                change = compare_photos(baseline, current, base_valid, valid)
                if not change.alignment.verified or change.alignment.shift_xy != (0., 0.) or change.changes is None:
                    raise ValueError(f"Expected verified same-view zero shift for {photo_id}")
                current_gray = grayscale(current)
                current_grad = gradient(current_gray)
                shared_gradient_valid = cv2.erode(change.valid.astype(np.uint8), np.ones((3,3), np.uint8)) != 0
            for stencil_id in stencils:
                _, _, folder, row = index[photo_id, stencil_id]
                identifier = stable_id(photo_id, stencil_id)
                asset_dir = f"native/{identifier}"
                assets = {role: copy_asset(output, f"{asset_dir}/{role}.png",
                                           resolve_input(folder, Path(file)))
                          for role, file in row["artifacts"].items()}
                original_cad = mask[:, :, 0] == stencil_id
                left, right = preview(cad, current, original_cad, row["expected_bbox"], valid)
                cad_crop, real_crop = marked_crops(output, assets, row, original_cad)
                canvas = Image.new("RGB", (1460, 952), BACKGROUND)
                draw = ImageDraw.Draw(canvas)
                draw.text((16, 12), f"{identifier} | {row['name']}", fill="white",
                          font=ImageFont.load_default(size=22))
                draw.text((16, 44), "Cyan marks target or expected location. Purple marks invalid alpha."
                          f" Native alpha overlap: {row['alpha_invalid_px']} invalid target pixels.",
                          fill="#c7d3df", font=ImageFont.load_default(size=16))
                paste_panel(canvas, (10, 72, 714, 490), left, "Full CAD | target stencil")
                paste_panel(canvas, (730, 72, 714, 490), right, "Full photograph | approximate location")
                paste_panel(canvas, (10, 575, 474, 360), cad_crop, "CAD crop | target with neighboring geometry", True)
                paste_panel(canvas, (488, 575, 474, 360), real_crop, "Real search crop | native detail", True)
                if change is not None:
                    _, _, base_folder, base_row = index[assembly.id, stencil_id]
                    if row["search_bbox"] != base_row["search_bbox"] or row["expected_bbox"] != base_row["expected_bbox"]:
                        raise ValueError(f"Reference crop and variant crop grids differ for {identifier}")
                    asset = copy_asset(output, f"{asset_dir}/primary_real_context.png",
                        resolve_input(base_folder, Path(base_row["artifacts"]["real_context"])))
                    assets["primary_real_context"] = asset
                    assets["primary_valid_alpha"] = copy_asset(output, f"{asset_dir}/primary_valid_alpha.png",
                        resolve_input(base_folder, Path(base_row["artifacts"]["valid_alpha"])))
                    base_context = read_image(output/asset)
                    paste_panel(canvas, (970, 575, 474, 360), base_context,
                                "Primary photo crop | physical state unverified", True)
                    expected = np.asarray(read_image(output/assets["expected_mask"]).convert("1"))
                    comparisons.append({"component_id": identifier, "photo_id": photo_id,
                                        "shift_xy": change.alignment.shift_xy,
                                        "alignment_patches": change.alignment.agreeing_patches,
                                        **evidence_for(row, change.valid, shared_gradient_valid, change, base_grad, current_grad,
                                                       base_gray, current_gray, expected)})
                board = f"boards/{identifier}.png"
                (output/"boards").mkdir(exist_ok=True)
                write_artifact(output/board, canvas)
                tiles[photo_id, stencil_id] = canvas
                records[photo_id, stencil_id] = {
                    "component_id": identifier, "name": row["name"], "board": board,
                    "full_cad": cad_file, "full_real": photo_file, "native": assets,
                    "expected_bbox_xyxy_exclusive": row["expected_bbox"],
                    "search_bbox_xyxy_exclusive": row["search_bbox"],
                    "alpha_invalid_pixels": row["alpha_invalid_px"],
                }
    rows = [records[key] for key in selected]
    sheet = Image.new("RGB", (1460, ((len(rows)+1)//2)*476), BACKGROUND)
    for i, key in enumerate(selected):
        sheet.paste(tiles[key].resize((730, 476), Image.Resampling.LANCZOS), (i%2*730, i//2*476))
    write_artifact(output/"contact_sheet.png", sheet)
    write_artifact(output/"review_index.json", {"entries": rows})
    if not (output/"annotation_template.json").exists():
        write_artifact(output/"annotation_template.json", {
            "allowed_statuses": LABELS,
            "instructions": "Open the full board, native crops and validity masks as needed. Leave a case blank until reviewed. Record visible evidence first. Use UNCERTAIN for unresolved identity, occlusion or ambiguous alignment. Physical absence requires evidence at the intended mounting position. Record the reviewer's observation or external verification source. The primary comparison crop has unknown physical part state.",
            "entries": [{"component_id": row["component_id"], "status": None, "visible_evidence": None,
                         "occlusion": None, "annotation_notes": None, "reviewer": None,
                         "verification_source": None} for row in rows],
        })
    write_artifact(output.parent/"real_reference_evidence.json",
                   {"interpretation": "Appearance evidence only. Primary physical component state unverified.",
                    "entries": comparisons})
    print(f"{len(rows)} blinded review cases | {len(comparisons)} verified zero-shift reference comparisons")


if __name__ == "__main__":
    main()
