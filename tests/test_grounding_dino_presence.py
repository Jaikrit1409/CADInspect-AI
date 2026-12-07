"""Synthetic policy fixtures only; these do not measure recognition performance."""
import numpy as np

from scripts.grounding_dino_presence import (
    audit_features, compatibility, decide, mask_geometry, reference_support,
)


GEOMETRY = {"family_geometry_supported": True}
REFERENCE = {"id": "synthetic_verified", "verified_identity": True, "independent_capture": True,
             "same_target": False, "matches_expected": True, "score": .91}


def test_independent_correspondence_can_promote_uncertain():
    evidence = compatibility(GEOMETRY, [REFERENCE], True, False)
    assert evidence == "supported_expected_correspondence"
    assert decide("UNCERTAIN", "associated", True, True, evidence)[0] == "PRESENT"


def test_occupancy_and_geometry_alone_cannot_establish_identity():
    assert compatibility(None, [], False, False) == "evidence_unavailable"
    assert compatibility(None, [], True, False) == "occupied_unidentified"
    assert compatibility(GEOMETRY, [], True, False) == "compatible_visible_family"
    assert compatibility(None, [REFERENCE], True, False) == "occupied_unidentified"
    assert decide("UNCERTAIN", "associated", True, True, "occupied_unidentified")[0] == "UNCERTAIN"


def test_same_site_unverified_and_conflicting_references_are_rejected():
    for rejected in ({"verified_identity": False}, {"same_target": True}, {"independent_capture": False}):
        assert reference_support([REFERENCE | rejected]) == "unavailable"
    other = REFERENCE | {"id": "look_alike", "matches_expected": False, "score": .89}
    assert compatibility(GEOMETRY, [REFERENCE, other], True, False) == "conflicting_identity"
    assert reference_support([REFERENCE, other]) == reference_support([other, REFERENCE])
    assert audit_features("missing", {}, {})["verified_distinct_references"] == []


def test_shared_hardware_and_visibility_keep_abstention():
    assert compatibility(GEOMETRY, [REFERENCE], True, True) == "unresolved_identity"
    ok = "supported_expected_correspondence"
    assert decide("UNCERTAIN", "ambiguous", True, True, ok)[0] == "UNCERTAIN"
    assert decide("UNCERTAIN", "associated", False, True, ok)[0] == "UNCERTAIN"
    assert decide("UNCERTAIN", "associated", True, False, ok)[0] == "UNCERTAIN"
    assert decide("UNCERTAIN", "associated", True, True, ok, True)[0] == "UNCERTAIN"
    for status in ("ABSENT", "NOT_ASSESSABLE"):
        assert decide(status, "associated", True, True, ok)[0] == status


def test_fragmented_stencil_counts_remain_separate():
    dominant = np.array([[1, 1, 0, 0]], dtype=bool)
    full = dominant | np.array([[0, 0, 0, 1]], dtype=bool)
    assert mask_geometry(full, dominant) == {"total_pixels": 3, "dominant_pixels": 2, "dominant_fraction": 2/3}
    assert mask_geometry(full, np.zeros_like(dominant)) is None
