"""Package native, prediction-blind assets for independent annotation."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadinspect.component_taxonomy import classify_name

OUTPUTS = ROOT / "outputs"
REVIEW = OUTPUTS / "step7a/independent_review"
DEST = OUTPUTS / "step7c/annotation"
SOURCE = ROOT / "tools/annotation"
RAW = ROOT / "data/raw"
PRIOR = OUTPUTS / "step7b/manual_review"
CENTER = "observed_mounting_site_center_xy"
BOX = "observed_component_bbox_xyxy_exclusive"
STATUSES = ("PRESENT", "ABSENT", "UNCERTAIN", "NOT_ASSESSABLE")

# CAD stencil and native geometry only. Base photos avoid duplicate variant sites.
COMPARISONS = {
    "TestCase2--028": "Lower-left plate bolt. Its dominant CAD region is 116 by 135 px, with a comparable lower-right site in the same photo. Small disconnected fragments remain in the reference.",
    "AI_sample_CAD--022": "Single 173 by 159 px CAD hex nut region on the lower-right assembly face. Compare perimeter and bore with the other nut sites in this photo.",
    "AI_sample_CAD--023": "Single 180 by 182 px CAD hex nut region near the middle of the assembly. Offers a different mounting site at comparable scale.",
    "AI_sample_CAD--026": "Single 157 by 160 px CAD hex nut region on the lower-left assembly face. Adds a distinct site with similar native support.",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def blank(case):
    return {
        "component_id": case["component_id"], "status": None,
        "image_size_wh": case["image_size_wh"], CENTER: None, BOX: None,
        "localization_verified": False, "visible_evidence": None,
        "identity_uncertainty": None, "occlusion": None, "reviewer": None,
        "verification_source": None, "annotation_notes": None,
    }


def main():
    manifest = read(ROOT / "configs/dataset_manifest.json")
    assemblies = {a["id"]: a for a in manifest["assemblies"]}
    photos = {key: a["real"] for key, a in assemblies.items()}
    photos.update({f'{v["assembly_id"]}__{v["id"]}': v["photo"] for v in manifest["photo_variants"]})
    pilot = {r["component_id"]: r for r in read(REVIEW / "review_index.json")["entries"]}
    independent = read(REVIEW / "annotation_template.json")["entries"]
    prior = read(PRIOR / "priority_mounting_site_annotations.json")["entries"]
    archive = PRIOR / "priority_mounting_site_review.zip"
    with zipfile.ZipFile(archive) as z:
        priority_blank = json.loads(z.read("annotation_template.json"))["entries"]
    reviewed = {r["component_id"]: r for r in prior}
    assert len(pilot) == len(independent) == 20 and len(reviewed) == len(priority_blank) == 6
    assert pilot.keys() == {r["component_id"] for r in independent}
    assert reviewed.keys() == {r["component_id"] for r in priority_blank} <= pilot.keys()
    assert all(v is None for r in independent + priority_blank for k, v in r.items() if k != "component_id")
    assert all(r["status"] in STATUSES and r["reviewer"] and r[CENTER] is None and r[BOX] is None for r in prior)
    assert not pilot.keys() & COMPARISONS.keys()
    assets = DEST / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    packaged = []
    for name in ("index.html", "style.css", "geometry.js", "app.js", "annotation_schema.json", "README.md"):
        shutil.copyfile(SOURCE / name, DEST / name)
        packaged.append(name)
    write(DEST / "preservation_hashes.json", {
        str(p.relative_to(ROOT).as_posix()): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (REVIEW / "annotation_template.json", archive, PRIOR / "priority_mounting_site_annotations.json")
    })

    cases = []
    for identifier in [*reviewed, *(key for key in pilot if key not in reviewed), *COMPARISONS]:
        photo_id, stencil = identifier.rsplit("--", 1)
        assembly_id = photo_id.split("__")[0]
        photo_source = RAW / photos[photo_id]
        photo = f"assets/{photo_id}{photo_source.suffix}"
        if photo not in packaged:
            shutil.copyfile(photo_source, DEST / photo)
            packaged.append(photo)
        with Image.open(photo_source) as image:
            size = list(image.size)
        folder = OUTPUTS / "components" / assembly_id
        component = next(r for r in read(folder / "components.json")["components"]
                         if r["stencil_value"] == int(stencil))
        cad = f"assets/{identifier}_cad.png"
        mask = f"assets/{identifier}_stencil.png"
        for key, asset in (("cad_context", cad), ("binary_mask", mask)):
            shutil.copyfile(folder / component["artifacts"][key], DEST / asset)
            packaged.append(asset)
        group = "reviewed" if identifier in reviewed else "pilot" if identifier in pilot else "comparison"
        case = {
            "component_id": identifier, "group": group, "name": component["name"],
            "family": str(classify_name(component["name"])), "photo": photo,
            "image_size_wh": size, "cad": cad, "stencil": mask,
            "projected_bbox": pilot[identifier]["expected_bbox_xyxy_exclusive"] if identifier in pilot else None,
        }
        if identifier in COMPARISONS:
            case["reason"] = COMPARISONS[identifier]
            case["cad_visibility"] = {k: component[k] for k in ("area_px", "bbox_xyxy_exclusive", "region_count")}
            case["physical_site_key"] = identifier
        cases.append(case)

    documents = {
        "review_index.json": {"entries": cases},
        "comparison_candidates.json": {"entries": [r for r in cases if r["group"] == "comparison"]},
        "reviewed_annotations.json": {"entries": [blank(c) | reviewed[c["component_id"]] for c in cases if c["group"] == "reviewed"]},
        "blank_annotations.json": {"entries": [blank(c) for c in cases if c["group"] == "pilot"]},
        "blank_comparisons.json": {"entries": [blank(c) for c in cases if c["group"] == "comparison"]},
    }
    for name, document in documents.items():
        write(DEST / name, document)
        packaged.append(name)
    path = DEST / "localization_review.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for name in sorted(packaged):
            z.write(DEST / name, name)
    print(f"{path} | {len(packaged)} files | {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
