"""Conservative component decisions for the versioned hybrid inspection contract."""
from math import dist

from .schemas import InspectionStatus as Status


def candidate_center(fusion, localization, diameter):
    """Return a fusion candidate only within the existing positional safeguard."""
    anchor = localization["center_xy"]
    observed = fusion["observed_candidate_xy"]
    if localization["ambiguous"] or anchor is None or observed is None:
        return None
    return observed if dist(observed, anchor) <= .15 * diameter else None


def hardware_status(fusion, site, localization, diameter, candidate_site=None):
    """Require component-specific fusion and independent appearance agreement."""
    if localization["ambiguous"] or localization["center_xy"] is None:
        return Status.UNCERTAIN, "No unique guarded mounting location."
    if fusion["status"] not in (Status.PRESENT, Status.ABSENT):
        return fusion["status"], fusion["rationale"]
    if candidate_center(fusion, localization, diameter) is None:
        return Status.UNCERTAIN, "Structural candidate does not corroborate the initialized site."
    needed = "OCCUPIED" if fusion["status"] == Status.PRESENT else "EMPTY"
    corroboration = candidate_site if candidate_site is not None else site
    if candidate_site is not None and {site["occupancy"], candidate_site["occupancy"]} == {"EMPTY", "OCCUPIED"}:
        return Status.UNCERTAIN, "Initial and observed centers give conflicting definitive occupancy evidence."
    if corroboration["occupancy"] != needed:
        return Status.UNCERTAIN, "Occupancy descriptor does not corroborate fusion at the selected structural site."
    return fusion["status"], fusion["rationale"]


def summarize(rows):
    definitive = {"PRESENT", "ABSENT"}
    assessed = [r for r in rows if r["reviewed"] in definitive]
    return {
        "reviewed_count": len(rows),
        "status_agreement": sum(r["reviewed"] == r["predicted"] for r in rows),
        "correct_definitive": sum(r["predicted"] == r["reviewed"] for r in assessed),
        "incorrect_definitive": sum(r["predicted"] in definitive and r["predicted"] != r["reviewed"] for r in assessed),
        "false_positives": sum(r["predicted"] == "PRESENT" and r["reviewed"] == "ABSENT" for r in assessed),
        "false_negatives": sum(r["predicted"] == "ABSENT" and r["reviewed"] == "PRESENT" for r in assessed),
        "abstentions": sum(r["predicted"] not in definitive for r in assessed),
        "definitive_coverage": sum(r["predicted"] in definitive for r in assessed)/len(assessed) if assessed else None,
    }
