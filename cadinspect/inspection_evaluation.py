"""Evaluate frozen inspection evidence on the reviewed development subset."""

from math import dist, isfinite
from statistics import mean, median


METHODS = {
    "identity": "Original CAD union-box midpoint on the native photo grid",
    "registration": "Saved global projected union-box midpoint",
    "classical_cv": "Saved best classical candidate box, including ambiguous diagnostic candidates",
    "dinov2_448": "Supported saved DINOv2 displacement at input cap 448",
    "local": "Accepted Step 7C.2 local refinement",
    "guarded_stencil": "Initialized guarded center selected by the corrected hybrid",
    "observed_structural": "Recovered corroborated structural candidate from the corrected hybrid",
}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def classification_metrics(rows, *, positive="PRESENT", negative="ABSENT"):
    """Keep unresolved outputs outside the confusion matrix and inside coverage."""
    labels = {positive, negative}
    definitive = [(truth, predicted) for truth, predicted in rows if truth in labels]
    unknown = [(truth, predicted) for truth, predicted in rows if truth not in labels]
    tp = sum(truth == positive and predicted == positive for truth, predicted in definitive)
    tn = sum(truth == negative and predicted == negative for truth, predicted in definitive)
    fp = sum(truth == negative and predicted == positive for truth, predicted in definitive)
    fn = sum(truth == positive and predicted == negative for truth, predicted in definitive)
    missed_positive = sum(truth == positive and predicted not in labels for truth, predicted in definitive)
    missed_negative = sum(truth == negative and predicted not in labels for truth, predicted in definitive)
    decided = tp + tn + fp + fn
    return {
        "reviewed_count": len(rows), "reviewed_definitive": len(definitive),
        "reviewed_uncertain": sum(truth == "UNCERTAIN" for truth, _ in unknown),
        "reviewed_other_nondefinitive": sum(truth != "UNCERTAIN" for truth, _ in unknown),
        "exact_status_agreements": sum(truth == predicted for truth, predicted in rows),
        "correct_definitive": tp + tn, "incorrect_definitive": fp + fn,
        "abstentions": missed_positive + missed_negative,
        "positive_label_abstentions": missed_positive,
        "negative_label_abstentions": missed_negative,
        "definitive_calls_on_definitive_labels": decided,
        "definitive_coverage": ratio(decided, len(definitive)),
        "true_positives": tp, "true_negatives": tn, "false_positives": fp, "false_negatives": fn,
        "decided_only_accuracy": ratio(tp + tn, decided),
        "decided_only_precision": ratio(tp, tp + fp),
        "decided_only_recall": ratio(tp, tp + fn),
    }


def recognition_evaluation(annotations, predictions, *, sources):
    by_id = {row["component_id"]: row for row in predictions}
    rows = []
    for ann in sorted(annotations, key=lambda row: row["component_id"]):
        if ann.get("status") is None:
            continue
        key = ann["component_id"]
        prediction = by_id[key]
        reviewed = ann["status"]
        rows.append({
            "component_id": key, "reviewed_component_status": reviewed,
            "predicted_component_status": prediction["final_status"],
            "occupancy_reference_proxy": {"PRESENT": "OCCUPIED", "ABSENT": "EMPTY"}.get(reviewed, reviewed),
            "predicted_occupancy": (prediction.get("occupancy_evidence") or {}).get("occupancy"),
        })
    return {
        "schema_version": 1, "sources": sources, "cases": rows,
        "component_identity": classification_metrics([
            (row["reviewed_component_status"], row["predicted_component_status"]) for row in rows
        ]),
        "occupancy_diagnostic": classification_metrics([
            (row["occupancy_reference_proxy"], row["predicted_occupancy"]) for row in rows
        ], positive="OCCUPIED", negative="EMPTY"),
        "metric_definitions": {
            "definitive_coverage": "Committed positive or negative decisions divided by reviewed definitive labels.",
            "confusion_matrix": "PRESENT is positive for component identity. OCCUPIED is positive for the "
                                "occupancy diagnostic. Unresolved predictions are recorded as abstentions, "
                                "including NOT_ASSESSABLE. They are excluded from FP and FN counts.",
            "decided_only_metrics": "Accuracy, precision and recall use committed decisions on definitive "
                                    "reviewed labels. Undefined ratios are null.",
            "occupancy_reference_proxy": "Reviewed PRESENT maps to OCCUPIED and ABSENT to EMPTY, as in "
                                         "Step 7D.3. This is a diagnostic proxy from the same reviews.",
        },
        "limitations": [
            "These reviewed examples were used during development and provide no independent generalization estimate.",
            "Unreviewed records are excluded. An occupancy agreement establishes neither exact component identity "
            "nor an independent ground-truth occupancy annotation.",
        ],
    }


def error_summary(errors):
    return {
        "count": len(errors),
        "mean_px": mean(errors) if errors else None,
        "median_px": median(errors) if errors else None,
        "maximum_px": max(errors) if errors else None,
    }


def paired_localization(baseline, candidate):
    shared = sorted(key for key in baseline.keys() & candidate.keys()
                    if baseline[key] is not None and candidate[key] is not None)
    before = error_summary([baseline[key] for key in shared])
    after = error_summary([candidate[key] for key in shared])
    return {
        "shared_component_ids": shared,
        "paired_count": len(shared),
        "baseline_available_count": sum(value is not None for value in baseline.values()),
        "candidate_available_count": sum(value is not None for value in candidate.values()),
        "baseline": before, "candidate": after,
        "mean_improvement_percent": (
            100 * (before["mean_px"] - after["mean_px"]) / before["mean_px"]
            if before["mean_px"] else None
        ),
    }


def _measurement(observed, estimate, state, *, ambiguous=None):
    if estimate is not None and (len(estimate) != 2 or not all(isfinite(v) for v in estimate)):
        raise ValueError("Invalid saved native center")
    return {"center_xy": estimate, "error_px": dist(observed, estimate) if estimate is not None else None,
            "state": state, "ambiguity": ambiguous, "bbox_iou": None}


def localization_evaluation(annotations, local_rows, predictions, *, sources):
    local = {row["component_id"]: row for row in local_rows}
    frozen = {row["component_id"]: row for row in predictions}
    rows = []
    oracle = []
    for ann in sorted(annotations, key=lambda row: row["component_id"]):
        actual = ann.get("observed_mounting_site_center_xy")
        if not ann.get("localization_verified") or actual is None:
            continue
        key = ann["component_id"]
        entry = local.get(key, {})
        if entry and entry["annotated_center_xy"] != actual:
            raise ValueError(f"Verified center disagrees with saved Step 7C.2 evaluation for {key}")
        estimates = {}
        for method in list(METHODS)[:5]:
            value = entry.get("methods", {}).get(method, {})
            estimates[method] = _measurement(
                actual, value.get("center_xy"), value.get("center_state", "unavailable"),
                ambiguous=entry.get("local_ambiguity") if method == "local"
                else entry.get("classical_ambiguity") if method == "classical_cv" else None,
            )
        location = frozen[key].get("localization") or {}
        anchor, candidate = location.get("center_xy"), location.get("corroborated_candidate_xy")
        estimates["guarded_stencil"] = _measurement(
            actual, anchor, location.get("method") or "unavailable", ambiguous=location.get("ambiguous"),
        )
        estimates["observed_structural"] = _measurement(
            actual, candidate, "candidate_only" if candidate is not None else "unavailable",
        )
        rows.append({"component_id": key, "verified_center_xy": actual, "methods": estimates})
        if diagnostic := entry.get("recognition_diagnostic", {}).get("oracle_human_center"):
            oracle.append({"component_id": key, "diagnostic": diagnostic})

    errors = {method: {row["component_id"]: row["methods"][method]["error_px"] for row in rows}
              for method in METHODS}
    stats = {}
    for method, values in errors.items():
        summary = error_summary([value for value in values.values() if value is not None])
        stats[method] = summary | {"verified_denominator": len(rows),
                                   "coverage": ratio(summary["count"], len(rows))}
    pairs = [(method, "identity") for method in METHODS if method != "identity"]
    pairs.extend(("local", method) for method in ("registration", "classical_cv", "dinov2_448"))
    pairs.append(("observed_structural", "guarded_stencil"))
    return {
        "schema_version": 1, "sources": sources, "verified_count": len(rows),
        "method_definitions": METHODS, "automatic_per_case": rows, "automatic_summary": stats,
        "paired_comparisons": [
            paired_localization(errors[baseline], errors[candidate])
            | {"baseline_method": baseline, "candidate_method": candidate}
            for candidate, baseline in pairs
        ],
        "human_center_oracle_diagnostics": oracle,
        "bbox_iou": None,
        "metric_definitions": {
            "error_px": "Euclidean distance between a saved estimate and verified center in native photo pixels.",
            "coverage": "Available method centers divided by all verified development centers.",
            "mean_improvement_percent": "100 × (baseline mean − candidate mean) / baseline mean on identical "
                                        "paired IDs. Null when the intersection is empty or baseline mean is zero.",
        },
        "limitations": [
            "Method summaries may have different denominators. Only paired rows support improvements.",
            "Classical diagnostic candidates can be spatially ambiguous.",
            "Human-center probes are separate diagnostics. Verified observed boxes and bounding-box IoU are unavailable.",
        ],
    }
