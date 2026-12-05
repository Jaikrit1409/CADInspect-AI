"""Compare independently verified native coordinates with saved localization evidence."""
from argparse import ArgumentParser
from math import hypot, isfinite
from pathlib import Path

if __package__:
    from .prepare_localization_review import BOX, CENTER, DEST, OUTPUTS, STATUSES, read, write
else:
    from prepare_localization_review import BOX, CENTER, DEST, OUTPUTS, STATUSES, read, write

METHODS = ("identity", "registration", "classical_cv", "structural", "dinov2_448")


def valid_point(point, size):
    return isinstance(point, list) and len(point) == 2 and all(
        type(value) in (int, float) and isfinite(value) and 0 <= value < bound
        for value, bound in zip(point, size)
    )


def valid_box(box, size):
    return (isinstance(box, list) and len(box) == 4 and all(type(n) is int for n in box)
            and 0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1])


def validate(document, cases):
    if not isinstance(document, dict) or not isinstance(document.get("entries"), list):
        raise ValueError("Expected an entries array")
    accepted = {}
    for row in document["entries"]:
        if not isinstance(row, dict) or not isinstance(row.get("component_id"), str):
            raise ValueError("Invalid annotation row")
        identifier = row["component_id"]
        if identifier not in cases or identifier in accepted:
            raise ValueError(f"Unknown or duplicate ID: {identifier}")
        size = cases[identifier]["image_size_wh"]
        actual = row.get("image_size_wh")
        if actual != size or any(type(n) is not int for n in actual):
            raise ValueError(f"Wrong photograph dimensions: {identifier}")
        status = row.get("status")
        if status is not None and status not in STATUSES:
            raise ValueError(f"Invalid classification: {identifier}")
        reviewer = row.get("reviewer")
        source = row.get("verification_source")
        if status and (not isinstance(reviewer, str) or not reviewer.strip()):
            raise ValueError(f"Missing reviewer: {identifier}")
        center, box = row.get(CENTER), row.get(BOX)
        if center is not None and not valid_point(center, size):
            raise ValueError(f"Center outside original photograph: {identifier}")
        if box is not None and (status != "PRESENT" or not valid_box(box, size)):
            raise ValueError(f"Invalid observed box: {identifier}")
        verified = row.get("localization_verified", False)
        if type(verified) is not bool or (
            verified and (not status or not (center or box) or not isinstance(source, str) or not source.strip())
        ):
            raise ValueError(f"Missing verification provenance or coordinates: {identifier}")
        accepted[identifier] = row
    return accepted


def box_center(box):
    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2] if box else None


def translated(point, displacement):
    return [a + b for a, b in zip(point, displacement)] if point is not None and displacement is not None else None


def box_iou(first, second):
    overlap = (
        max(0, min(first[2], second[2]) - max(first[0], second[0]))
        * max(0, min(first[3], second[3]) - max(first[1], second[1]))
    )
    area = (first[2] - first[0]) * (first[3] - first[1]) + (second[2] - second[0]) * (second[3] - second[1])
    return overlap / (area - overlap)


def measure(annotation, point, box, expected_box):
    result = dict.fromkeys(("dx_px", "dy_px", "error_px", "error_over_expected_diagonal", "bbox_iou"))
    center, observed_box = annotation.get(CENTER), annotation.get(BOX)
    if not annotation.get("localization_verified"):
        return {"center_state": "unavailable_unverified_annotation",
                "box_state": "unavailable_unverified_annotation", **result}
    center_state = "unavailable_missing_center" if center is None else "unavailable_candidate_center"
    box_state = "unavailable_missing_box" if observed_box is None else "unavailable_candidate_box"
    if center is not None and point is not None:
        dx, dy = point[0] - center[0], point[1] - center[1]
        error = hypot(dx, dy)
        diagonal = hypot(expected_box[2] - expected_box[0], expected_box[3] - expected_box[1]) if expected_box else 0
        center_state = "measured"
        result.update(dx_px=dx, dy_px=dy, error_px=error,
                      error_over_expected_diagonal=error / diagonal if diagonal else None)
    if observed_box is not None and box is not None:
        box_state = "measured"
        result["bbox_iou"] = box_iou(observed_box, box)
    return {"center_state": center_state, "box_state": box_state, **result}


def optional(path, key):
    return read(path)[key] if path.is_file() else []


def candidates(case, outputs, structural, deep):
    identifier = case["component_id"]
    photo, stencil = identifier.rsplit("--", 1)
    assembly, number = photo.split("__")[0], int(stencil)
    cad = next((r for r in optional(outputs / "components" / assembly / "components.json", "components")
                if r["stencil_value"] == number), {})
    projected = next((r for r in optional(outputs / "registration" / photo / "projected_components.json", "components")
                      if r["reference_stencil"] == number), {})
    cv = next((r for r in optional(outputs / "inspection_cv" / photo / "component_evidence.json", "components")
               if r["stencil_value"] == number), {})
    identity_box = cad.get("bbox_xyxy_exclusive") if cad.get("image_size_wh") == case["image_size_wh"] else None
    registration_box = projected.get("bbox_xyxy_exclusive")
    match_box = ((cv.get("match") or {}).get("best") or {}).get("bbox")
    expected = cv.get("expected_bbox") or registration_box or identity_box
    structural_record = structural.get(identifier, {}).get("decision", {})
    spatial = deep.get(identifier, {})
    best = spatial.get("spatial_at_best") or {}
    displacement = spatial.get("displacement_native_xy")
    dino_point = dino_box = None
    if (displacement is not None and not spatial.get("unavailable_reason")
            and spatial.get("available_patch_radius", 0) > 0 and not best.get("ambiguous", True)
            and min(spatial["reference_target_patches"], spatial["search_target_patches"], best["comparable_patches"]) >= 3):
        dino_expected = cv.get("expected_bbox")
        dino_point = translated(box_center(dino_expected), displacement)
        dino_box = translated(dino_expected, displacement * 2)
    return expected, {
        "identity": (box_center(identity_box), identity_box),
        "registration": (box_center(registration_box), registration_box),
        "classical_cv": (box_center(match_box), match_box),
        "structural": (structural_record.get("observed_candidate_xy"), None),
        "dinov2_448": (dino_point, dino_box),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--index", type=Path, default=DEST / "review_index.json")
    parser.add_argument("--artifacts", type=Path, default=OUTPUTS)
    parser.add_argument("--output", type=Path, default=OUTPUTS / "step7c/localization_evaluation.json")
    args = parser.parse_args()
    cases = {r["component_id"]: r for r in read(args.index)["entries"]}
    annotations = validate(read(args.annotations), cases)
    structure = {r["decision"]["component_id"]: r for r in optional(
        args.artifacts / "step7b/fusion/component_evidence.json", "rows")}
    deep = {r["component_id"]: next((v["cad_to_photo"] for v in r["resolutions"] if v["input_cap"] == 448), {})
            for r in optional(args.artifacts / "step7a/dinov2/pilot_results.json", "cases")}
    results = []
    for identifier, case in cases.items():
        row = annotations.get(identifier, {})
        expected, observed = candidates(case, args.artifacts, structure, deep)
        methods = {k: measure(row, *observed[k], expected) for k in METHODS}
        if identifier not in annotations:
            for item in methods.values():
                item.update(center_state="unavailable_missing_annotation", box_state="unavailable_missing_annotation")
        results.append({"component_id": identifier, "methods": methods})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, {"entries": results})
    count = sum(r.get("localization_verified", False) for r in annotations.values())
    print(f"{count} verified localization annotations | {args.output.resolve()}")


if __name__ == "__main__":
    main()
