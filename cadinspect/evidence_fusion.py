"""Interpretable, structural-first mounting-site decisions."""

from dataclasses import dataclass
import math

import numpy as np

from .component_taxonomy import ComponentFamily as Family
from .schemas import InspectionStatus


@dataclass(frozen=True)
class FusionConfig:
    max_registration_rmse: float = 20.
    min_rim_coverage: float = .39
    min_rim_sectors: int = 5
    min_contiguous_fraction: float = .15
    min_radial_consistency: float = .69
    min_dark_interior: float = 12.
    min_outward_step: float = 9.
    max_opening_inner_edges: float = .50
    anomaly_change_fraction: float = .20


def expected_center(item):
    a,b,c,d=item["expected_bbox_xyxy_exclusive"]
    return (a+c-1)/2,(b+d-1)/2


def compatible_peers(item, rows):
    """Compare unlabelled same-view profiles at compatible apparent scales."""
    rims = item["structure"].partial_rim_candidates
    if not rims or item["structure"].family not in {Family.BOLT_OR_SCREW,Family.NUT,Family.WASHER}:
        return []
    r = rims[0]
    output=[]
    for other in rows:
        if (other is item or other["photo_id"]!=item["photo_id"]
                or other["structure"].family!=item["structure"].family
                or not other["structure"].partial_rim_candidates):
            continue
        s=other["structure"].partial_rim_candidates[0]
        ratio=math.prod(s.radii_xy)/math.prod(r.radii_xy)
        if not .55<=ratio<=1.8 or min(r.edge_coverage,s.edge_coverage)<.32:
            continue
        a,b=(np.asarray(candidate.profile,dtype=float) for candidate in (r,s))
        if min(a.std(),b.std()) < 3:
            continue
        distance=float(np.mean(np.abs((a-a.mean())/a.std()-(b-b.mean())/b.std())))
        output.append({"component_id":other["component_id"],"profile_distance":distance,
                       "diameter_ratio":math.sqrt(ratio),"quality":min(r.edge_coverage,s.edge_coverage),
                       "source":"unlabelled same-photograph CAD-indexed site"})
    return sorted(output,key=lambda x:(x["profile_distance"],-x["quality"],x["component_id"]))[:3]


def fuse(item, peers=(), config=FusionConfig()):
    structure=item["structure"]
    reg=item.get("registration") or {}
    cv=item.get("classical_cv") or {}
    deep=item.get("dino") or {}
    change=item.get("real_reference") or {}
    expected=expected_center(item)
    support=[]
    contradictions=[]
    observed=None
    rms=reg.get("held_out_rmse_px")
    quality="unavailable"
    physical_alpha=structure.alpha_valid_fraction
    exact_rims=[]
    if structure.boundary:
        support.append(f"Classical structural boundary coverage {structure.boundary.coverage:.2f}.")
    if cv.get("best"):
        support.append(f"Classical CV local edge similarity {cv['best']['edge_similarity']:.2f}, used as context.")
        if cv.get("ambiguous"):
            contradictions.append("Classical CV has a competing location.")
    if deep.get("masked_cosine") is not None:
        support.append(f"DINOv2 masked appearance cosine {deep['masked_cosine']:.2f}, used as context.")
    if deep.get("spatial"):
        if deep["spatial"]["ambiguous"]:
            contradictions.append("DINOv2 spatial search has a competing location.")
        else:
            support.append("DINOv2 has a supported bounded spatial candidate.")
    if peers:
        support.append(f"{len(peers)} compatible unlabelled same-photo reference profiles.")
    anomaly=(change.get("localized_change_fraction") or 0) >= config.anomaly_change_fraction
    if anomaly:
        contradictions.append("Localized appearance anomaly; cause and primary part state unverified.")
    for rim in structure.partial_rim_candidates:
        if (rim.edge_coverage>=config.min_rim_coverage and sum(rim.coverage_sectors)>=config.min_rim_sectors
                and rim.longest_run_fraction>=config.min_contiguous_fraction
                and rim.radial_consistency>=config.min_radial_consistency):
            exact_rims.append(rim)
    openings=[r for r in exact_rims
              if (r.center_minus_context<=-config.min_dark_interior and r.radial_step>=config.min_outward_step
                  and r.inner_edge_coverage<=config.max_opening_inner_edges)]
    parts=[]
    for candidate in structure.component_candidates:
        required={"bolt_head_candidate":{"external_polygonal_drive_candidate","internal_drive_candidate"},
                  "polygonal_nut_candidate":{"central_bore_candidate"},
                  "concentric_washer_candidate":{"concentric_centers"}}.get(candidate.kind,set())
        if required.intersection(candidate.cues):
            parts.append(candidate)
    selected = parts[0].contour.center_xy if parts else openings[0].center_xy if openings else None
    if exact_rims:
        support.append(f"{len(exact_rims)} plausible partial rim(s) before occupancy checks.")
    if openings:
        support.append("Distributed partial rim, coherent outward brightening, and limited internal edges support an opening.")
    if parts:
        support.append(f"Component-specific outline and interior geometry: {parts[0].kind}.")
    conflict = bool(parts and openings and math.dist(parts[0].contour.center_xy,openings[0].center_xy) > 5.)
    if conflict:
        contradictions.append("Component and opening cues point to different candidate sites.")
    if structure.ambiguous:
        contradictions.append("Structural search found competing geometry.")
    opening_ambiguity = len(openings)>1 and abs(openings[1].score-openings[0].score)<.07 and math.dist(
        openings[0].center_xy,openings[1].center_xy)>8
    if opening_ambiguity:
        contradictions.append("Multiple partial openings compete within the search window.")
    if selected and not (conflict or structure.ambiguous or opening_ambiguity):
        ox,oy=item["origin"]
        observed=(selected[0]+ox,selected[1]+oy)
        quality="candidate only; approximate alignment"
    if not reg.get("approximate") or rms is None or rms > config.max_registration_rmse:
        status, reason = InspectionStatus.UNCERTAIN,"Registration cannot localize this site reliably."
    elif structure.status == InspectionStatus.NOT_ASSESSABLE:
        status, reason = InspectionStatus.NOT_ASSESSABLE,"No assessable target pixels."
    elif physical_alpha is None or physical_alpha < .85 or structure.cue_summary=="insufficient_resolution":
        status, reason = InspectionStatus.UNCERTAIN,"Invalid or insufficiently resolved native target support."
    elif anomaly or conflict or structure.ambiguous or opening_ambiguity:
        status, reason = InspectionStatus.UNCERTAIN,"Conflicting or altered appearance prevents a physical decision."
    elif parts:
        status, reason = InspectionStatus.PRESENT,"Component-specific geometry supports occupation at the candidate site."
    elif openings and structure.family is Family.BOLT_OR_SCREW:
        status, reason = InspectionStatus.ABSENT,"Recess-like rim and interior geometry support an open fastener site."
    else:
        status, reason = InspectionStatus.UNCERTAIN,"No distinctive component geometry or confirmed empty mounting opening."
    return {"component_id":item["component_id"],"status":status,"supporting_evidence":support,
            "contradictory_evidence":contradictions,"expected_location_xy":expected,
            "observed_candidate_xy":observed,"localization_quality":quality,"rationale":reason,
            "peer_comparisons":list(peers)}
