"""Generate reporting artifacts from frozen hybrid predictions and evaluation."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.inspect_hybrid import OUT, STATUSES, verify_contract
from scripts.prepare_localization_review import read, write


def photo_summary(records):
    counts = defaultdict(Counter)
    for record in records:
        counts[record["photo_id"]][record["final_status"]] += 1
    return [{"photo_id": photo, "total": sum(statuses.values()),
             "status_counts": {status: statuses[status] for status in sorted(STATUSES)}}
            for photo, statuses in sorted(counts.items())]


def decision_audit(records, evaluation):
    indexed = {r["component_id"]: r for r in records}
    uncertain = [r for r in records if r["final_status"] == "UNCERTAIN"]
    primary = Counter(r["decision_rationale"] for r in uncertain)
    flags = Counter()
    for row in uncertain:
        occupancy = row["occupancy_evidence"] or {}
        fusion = occupancy.get("fusion", {})
        identity = row["identity_evidence"] or {}
        validity = row["validity"]
        conditions = {
            "localization_ambiguity": row["localization"]["ambiguous"],
            "probed_occupancy_uncertain": occupancy.get("occupancy") == "UNCERTAIN",
            "probed_without_exact_identity_support": bool(occupancy) and not identity.get("expected_component_supported"),
            "projected_invalid_alpha": bool(validity["projected_invalid_alpha_px"]),
            "target_validity_below_85_percent": validity["target_fraction"] is not None and validity["target_fraction"] < .85,
            "occlusion_unverified": validity["occlusion"] is None,
            "competing_classical_location": bool((row["evidence_provenance"]["classical_match"] or {}).get("ambiguous")),
            "explicit_fusion_conflict": fusion.get("rationale", "").startswith("Conflicting"),
            "probed_without_observed_fusion_candidate": bool(occupancy) and fusion.get("observed_candidate_xy") is None,
        }
        for name, value in conditions.items():
            flags[name] += int(value)
    cases = []
    for entry in evaluation["rows"]:
        row = indexed[entry["component_id"]]
        cases.append(entry | {key: row[key] for key in ("localization", "occupancy_evidence",
                      "identity_evidence", "decision_rationale", "validity")})
    recovered = [r for r in cases if r["localization"].get("corroborated_candidate_xy") is not None]
    return {"development_only": True, "uncertain_total": len(uncertain),
            "primary_reasons": dict(primary), "overlapping_flags": dict(flags),
            "reviewed_cases": cases, "recovered_reviewed_candidates": [r["component_id"] for r in recovered],
            "component_decisions": evaluation["cad_only"], "occupancy_diagnostic": evaluation["site_occupancy_diagnostic"],
            "limitations": ["Occupancy appearance does not establish exact component identity.",
                            "Guarded and observed locations remain approximate. Physical occlusion is unverified.",
                            "Functional acceptance remains open. No independent accuracy estimate."],
            "bbox_iou": "unavailable"}


def main():
    records = read(OUT/"inspection.json")["records"]
    verify_contract(records)
    write(OUT/"per_photo_summary.json", {"total": len(records), "photographs": photo_summary(records)})
    write(OUT/"decision_audit.json", decision_audit(records, read(OUT/"evaluation.json")))


if __name__ == "__main__":
    main()
