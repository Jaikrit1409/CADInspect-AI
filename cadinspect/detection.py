"""Typed visual evidence and conservative provisional decision rules."""

from dataclasses import dataclass
import math

from .change_detection import ComponentChange
from .components import Box, Point
from .matching import LocalMatch
from .schemas import InspectionStatus


@dataclass(frozen=True)
class DecisionConfig:
    min_area_px: int = 100
    min_valid_fraction: float = .95
    min_size_to_error: float = 3.5
    sparse_multiplier: float = 1.5
    min_edge: float = .76
    min_structure: float = .48
    min_orientation: float = .77
    min_empty_similarity: float = .87
    max_edge_for_absence: float = .35
    min_change_for_absence: float = .35

    def __post_init__(self):
        ratios = (self.min_valid_fraction, self.min_edge, self.min_structure, self.min_orientation,
                  self.min_empty_similarity, self.max_edge_for_absence, self.min_change_for_absence)
        if (self.min_area_px < 1 or not all(0 < n <= 1 for n in ratios)
                or self.max_edge_for_absence >= self.min_edge
                or not math.isfinite(self.min_size_to_error) or self.min_size_to_error <= 0
                or not math.isfinite(self.sparse_multiplier) or self.sparse_multiplier < 1):
            raise ValueError("Invalid decision thresholds")


@dataclass(frozen=True)
class RegistrationEvidence:
    method: str | None
    model: str | None
    held_out_rmse_px: float | None
    held_out_count: int
    held_out_hull_fraction: float
    sparse_support: bool
    approximate: bool


@dataclass(frozen=True)
class VerifiedEmptyEvidence:
    """External corroboration from a verified empty template or independent observation."""

    source: str
    similarity: float

    def __post_init__(self):
        if not self.source.strip() or not 0 <= self.similarity <= 1:
            raise ValueError("Verified empty evidence needs provenance and a valid similarity")


@dataclass(frozen=True)
class ComponentEvidence:
    assembly_id: str
    photo_id: str
    stencil_value: int
    name: str
    node_id: int
    cad_area_px: int
    cad_bbox: Box | None
    cad_crop_origin_xy: Point | None
    largest_region_px: int
    region_count: int
    expected_bbox: Box | None
    search_bbox: Box | None
    search_radius_px: int | None
    expected_visibility: str | None
    valid_fraction: float | None
    candidate_valid_fraction: float | None
    registration: RegistrationEvidence
    match: LocalMatch | None
    competing_stencils: tuple[int, ...] = ()
    change: ComponentChange | None = None
    verified_empty: VerifiedEmptyEvidence | None = None
    warnings: tuple[str, ...] = ()
    projected_area_px: int | None = None
    valid_projected_px: int | None = None
    alpha_invalid_px: int | None = None
    clipped_px: int | None = None


@dataclass(frozen=True)
class Decision:
    status: InspectionStatus
    evidence_sufficient: bool
    reasons: tuple[str, ...]


def classify(evidence: ComponentEvidence, config: DecisionConfig = DecisionConfig()) -> Decision:
    if evidence.cad_area_px == 0:
        return Decision(InspectionStatus.NOT_ASSESSABLE, False, ("The CAD stencil has no visible pixels.",))
    if not evidence.registration.approximate or evidence.expected_bbox is None:
        return Decision(InspectionStatus.NOT_ASSESSABLE, False, ("No supported projected region.",))
    if evidence.valid_fraction is None or evidence.valid_fraction == 0:
        return Decision(InspectionStatus.NOT_ASSESSABLE, False, ("No valid photo pixels in expected support.",))
    reasons = []
    if evidence.cad_area_px < config.min_area_px:
        reasons.append("CAD stencil is too small for a reliable comparison.")
    error = evidence.registration.held_out_rmse_px
    factor = config.min_size_to_error * (config.sparse_multiplier if evidence.registration.sparse_support else 1)
    if error is None or math.sqrt(evidence.largest_region_px) < factor * max(error, 1):
        reasons.append("Registration error and sparse coverage limit local interpretation at this component scale.")
    if evidence.valid_fraction < config.min_valid_fraction:
        reasons.append("Expected support has insufficient valid alpha or is clipped.")
    if evidence.competing_stencils or (evidence.match is not None and evidence.match.ambiguous):
        reasons.append("Local evidence is spatially ambiguous or shared by other stencils.")
    candidate = evidence.match.best if evidence.match else None
    if candidate is None:
        reasons.append(evidence.match.reason if evidence.match and evidence.match.reason
                       else "No interpretable local match.")
    elif (evidence.candidate_valid_fraction is None
          or evidence.candidate_valid_fraction < config.min_valid_fraction):
        reasons.append("Candidate support has insufficient valid alpha.")
    if reasons:
        return Decision(InspectionStatus.UNCERTAIN, False, tuple(reasons))

    if (candidate.edge_similarity >= config.min_edge
            and candidate.structural_similarity is not None and candidate.structural_similarity >= config.min_structure
            and candidate.orientation_similarity is not None and candidate.orientation_similarity >= config.min_orientation):
        return Decision(InspectionStatus.PRESENT, True,
                        ("Strong unique local boundary, gradient structure and orientation support.",))
    empty = evidence.verified_empty
    if (empty is not None and empty.similarity >= config.min_empty_similarity
            and evidence.change is not None and evidence.change.changed_fraction is not None
            and evidence.change.changed_fraction >= config.min_change_for_absence
            and candidate.edge_similarity <= config.max_edge_for_absence):
        return Decision(InspectionStatus.ABSENT, True,
                        ("Verified empty reference corroborates local change and weak component support.",))
    return Decision(InspectionStatus.UNCERTAIN, False,
                    ("Local visual support is insufficient for presence.",
                     "Weak matching or change alone cannot distinguish absence from appearance or alignment differences."))
