"""Build case and dataset reports from frozen inspection and visualization evidence."""

from collections import Counter
from pathlib import Path

from .config import relative_path
from .schemas import InspectionStatus


SCHEMA_VERSION = 1
CONCLUSIONS = ("PASS", "FAIL", "INCONCLUSIVE")
STATUS_LISTS = {
    "confirmed_missing_components": "ABSENT",
    "uncertain_components": "UNCERTAIN",
    "not_assessable_components": "NOT_ASSESSABLE",
}
LIMITATIONS = (
    "All configured stencil records are required for PASS, including NOT_ASSESSABLE records.",
    "An empty confirmed-missing list can coexist with unresolved components.",
    "Expected photo geometry depends on saved registration. Structural candidates are tentative.",
    "Physical occlusion and independent part-level accuracy are unverified.",
    "The available local comparison metrics do not support an overall similarity score.",
)


def count_statuses(records):
    counts = Counter(record["final_status"] for record in records)
    unknown = counts.keys() - set(InspectionStatus)
    if unknown:
        raise ValueError(f"Unknown inspection statuses: {sorted(unknown)}")
    return {status.value: counts[status] for status in InspectionStatus}


def inspection_conclusion(counts):
    """Require affirmative presence for every configured component to conclude PASS."""
    if counts["ABSENT"]:
        return "FAIL"
    if counts["PRESENT"] and not (counts["UNCERTAIN"] or counts["NOT_ASSESSABLE"]):
        return "PASS"
    return "INCONCLUSIVE"


def _component(row, node_id):
    cad = row["cad_geometry"]
    photo = row.get("projected_geometry")
    location = row.get("localization") or {}
    provenance = row.get("evidence_provenance") or {}
    observed = location.get("corroborated_candidate_xy")
    photo_mask = None
    if photo and photo.get("mask_path") is not None:
        source = relative_path(provenance.get("projection"), "projection provenance")
        photo_mask = (source.parent / relative_path(photo["mask_path"], "photo mask")).as_posix()
    projected = dict(photo, mask_path=photo_mask) if photo is not None else None
    classical = provenance.get("classical_match") or {}
    return {
        "component_id": row["component_id"],
        "component_name": row["name"],
        "node_id": node_id,
        "stencil_value": row["stencil_value"],
        "component_family": row.get("family"),
        "final_status": row["final_status"],
        "decision_rationale": row["decision_rationale"],
        "expected_geometry": {
            "cad_stencil": cad,
            "photo_projection": projected,
            "initialized_site_xy": location.get("center_xy"),
        },
        "observed_geometry": None if observed is None else {
            "kind": "structural_candidate",
            "center_xy": observed,
            "source_field": "localization.corroborated_candidate_xy",
        },
        "localization": {
            "ambiguous": location.get("ambiguous"),
            "classical_match_ambiguous": classical.get("ambiguous"),
            "method": location.get("method"),
            "quality": location.get("quality"),
            "alternatives": location.get("alternatives"),
        },
        "occupancy_evidence": row.get("occupancy_evidence"),
        "component_identity_evidence": row.get("identity_evidence"),
        "image_validity": row.get("validity"),
        "evidence_provenance": provenance or None,
        "reference_assisted_evidence": row.get("reference_assisted"),
    }


def build_case_report(case_id, records, *, node_ids, sources, artifacts, provenance, warnings=()):
    """Export native coordinates and evidence without deriving new predictions."""
    components = [_component(row, node_ids.get(row["stencil_value"]))
                  for row in sorted(records, key=lambda row: row["stencil_value"])]
    counts = count_statuses(components)
    report = {
        "schema_version": SCHEMA_VERSION,
        "case_id": case_id,
        "sources": sources,
        "component_count": len(components),
        "status_counts": counts,
        "overall_conclusion": inspection_conclusion(counts),
        "overall_similarity": None,
        "component_results": components,
        "visualization_artifacts": artifacts,
        "evidence_provenance": provenance,
        "known_limitations": [*LIMITATIONS, *warnings],
    }
    for key, status in STATUS_LISTS.items():
        report[key] = [row["component_id"] for row in components if row["final_status"] == status]
    validate_case_report(report)
    return report


def validate_case_report(report):
    """Check cross-field report invariants that the JSON Schema cannot express."""
    if type(report.get("schema_version")) is not int or report["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported inspection report schema version")
    components = report["component_results"]
    if not components or len(components) != report["component_count"]:
        raise ValueError("Component inventory does not match the total")
    identifiers = {row["component_id"] for row in components}
    stencils = {row["stencil_value"] for row in components}
    if len(identifiers) != len(components) or len(stencils) != len(components):
        raise ValueError("Duplicate report component ID or stencil value")
    counts = count_statuses(components)
    if counts != report["status_counts"] or inspection_conclusion(counts) != report["overall_conclusion"]:
        raise ValueError("Status counts or overall conclusion disagree with component results")
    for key, status in STATUS_LISTS.items():
        if report[key] != [row["component_id"] for row in components if row["final_status"] == status]:
            raise ValueError(f"{key} does not match component results")
    if report["overall_similarity"] is not None:
        raise ValueError("The frozen evidence has no overall similarity measure")
    for row in components:
        if (row["expected_geometry"]["cad_stencil"]["area_px"] == 0
                and row["final_status"] != "NOT_ASSESSABLE"):
            raise ValueError(f"{row['component_id']} has a definitive status with zero CAD area")


def build_dataset_report(reports, case_paths, provenance):
    counts = count_statuses(row for report in reports for row in report["component_results"])
    conclusions = Counter(report["overall_conclusion"] for report in reports)
    return {
        "schema_version": SCHEMA_VERSION,
        "case_count": len(reports),
        "component_count": sum(counts.values()),
        "status_counts": counts,
        "overall_conclusion": inspection_conclusion(counts),
        "case_conclusion_counts": {label: conclusions[label] for label in CONCLUSIONS},
        "overall_similarity": None,
        "cases": [{
            "case_id": report["case_id"],
            "report_path": Path(case_paths[report["case_id"]]).as_posix(),
            "component_count": report["component_count"],
            "status_counts": report["status_counts"],
            "overall_conclusion": report["overall_conclusion"],
        } for report in reports],
        "evidence_provenance": provenance,
        "known_limitations": list(LIMITATIONS),
    }


def render_summary(dataset_report):
    columns = ("PRESENT", "ABSENT", "UNCERTAIN", "NOT_ASSESSABLE")
    lines = [
        "# Inspection summary",
        "",
        f"Dataset conclusion **{dataset_report['overall_conclusion']}** across "
        f"{dataset_report['case_count']} cases and {dataset_report['component_count']} component records.",
        "",
        "| Case | Conclusion | Present | Confirmed missing | Uncertain | Not assessable |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in dataset_report["cases"]:
        counts = " | ".join(str(row["status_counts"][status]) for status in columns)
        lines.append(f"| [{row['case_id']}]({row['report_path']}) | {row['overall_conclusion']} | {counts} |")
    totals = " | ".join(str(dataset_report["status_counts"][status]) for status in columns)
    lines.append(f"| **Total** | **{dataset_report['overall_conclusion']}** | {totals} |")
    lines.extend(("", *dataset_report["known_limitations"], "", "[Dataset report](dataset_report.json)", ""))
    return "\n".join(lines)
