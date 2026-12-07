"""Experimental reference-assisted component anomaly reporting."""

import json
import argparse
from pathlib import Path


def classify_component(
    component,
    min_area=1000,
    min_overlap=1000,
    min_coverage=30.0,
):
    area = component["original_stencil_area"]
    identity = component["identity_coverage_pct"]
    minimum = component["min_coverage_pct"]
    maximum = component["max_coverage_pct"]
    overlap = component["identity_changed_pixels"]
    min_overlap_observed = component["min_changed_pixels"]

    if area == 0:
        return "NOT_ASSESSABLE"

    if identity is None or minimum is None or maximum is None:
        return "INSUFFICIENT_EVIDENCE"

    if area < min_area:
        return "INSUFFICIENT_EVIDENCE"

    if component.get("minimum_valid_fraction", 0) < 0.95:
        return "INSUFFICIENT_EVIDENCE"

    if maximum == 0:
        return "NO_CHANGE_DETECTED"

    if (
        minimum >= min_coverage
        and min_overlap_observed >= min_overlap
    ):
        return "SIGNIFICANT_CHANGE"

    if (
        maximum >= min_coverage
        and component["max_changed_pixels"] >= min_overlap
    ):
        return "ALIGNMENT_SENSITIVE_CHANGE"

    return "LIMITED_CHANGE"


def build_report(data):
    results = []

    for variant in data["variants"]:
        records = []

        trials = variant["trials"]

        if not trials:
            raise ValueError("Missing translation trials")

        for component in variant["component_summaries"]:
            record = dict(component)

            sid = record["id"]
            area = record["original_stencil_area"]

            observations = [
                row
                for trial in trials
                for row in trial["components"]
                if row["id"] == sid
            ]

            if len(observations) != len(trials):
                raise ValueError(
                    f"Incomplete observations for ID {sid}"
                )

            record["minimum_valid_fraction"] = (
                min(
                    row["valid_area"] / area
                    for row in observations
                )
                if area > 0 else 0.0
            )

            record["anomaly_status"] = classify_component(
                record
            )

            record["presence_status"] = (
                "NOT_ASSESSABLE"
                if area == 0 else "UNCERTAIN"
            )

            records.append(record)

        counts = {}

        for record in records:
            status = record["anomaly_status"]
            counts[status] = counts.get(status, 0) + 1

        results.append({
            "filename": variant["filename"],
            "translation_trials": len(trials),
            "anomaly_counts": counts,
            "components": records,
            "physical_absence_verified": False
        })

    return {
        "method": "reference_assisted_visual_anomaly",
        "experimental": True,
        "reference_required": True,
        "reference_completeness_verified": False,
        "independent_validation": False,
        "thresholds": {
            "minimum_stencil_area": 1000,
            "minimum_overlap_pixels": 1000,
            "minimum_change_coverage_pct": 30.0,
            "minimum_valid_fraction": 0.95
        },
        "limitations": [
            "Thresholds are exploratory.",
            "Translation stress tests are not confidence intervals.",
            "Rotation and scale uncertainty are not evaluated.",
            "Visual change does not establish physical absence.",
            "Small components may have insufficient evidence.",
            "The reference assembly is not verified complete."
        ],
        "variants": results
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "outputs/step7f/final_evaluation/"
            "alignment_sensitivity.json"
        )
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/step7f/final_evaluation/"
            "reference_anomaly_report.json"
        )
    )

    args = parser.parse_args()

    data = json.loads(
        args.input.read_text(encoding="utf-8")
    )

    report = build_report(data)

    args.output.parent.mkdir(
        parents=True, exist_ok=True
    )

    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    for variant in report["variants"]:
        print("\n=====", variant["filename"], "=====")
        print("Counts:", variant["anomaly_counts"])

        for row in variant["components"]:
            if row["anomaly_status"] in {
                "SIGNIFICANT_CHANGE",
                "ALIGNMENT_SENSITIVE_CHANGE"
            }:
                print(
                    f"ID={row['id']:02d} | "
                    f"{row['name']} | "
                    f"{row['anomaly_status']} | "
                    f"minimum={row['min_coverage_pct']:.2f}% | "
                    f"maximum={row['max_coverage_pct']:.2f}%"
                )

    print("\nSaved:", args.output)


if __name__ == "__main__":
    main()
