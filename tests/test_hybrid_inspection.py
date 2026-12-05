from pathlib import Path

import cv2
import pytest

from cadinspect.hybrid_inspection import candidate_center, hardware_status, summarize
from scripts.inspect_hybrid import candidate_centers, probe_site, verify_contract
import numpy as np


def test_ambiguous_geometry_preserves_alternatives():
    geometry = {"candidates":[{"center":[5,6]},{"center":[20,30]}],"strategies":{"F":None}}
    result = candidate_centers(geometry,np.eye(3),(100,100),{})
    assert result["guarded_identity"] is None and result["guarded_global"] is None
    assert result["identity"] == [[5.,6.],[20.,30.]]


@pytest.mark.parametrize("ambiguous, center, occupancy, expected", [
    (False, [10,10], "EMPTY", "ABSENT"),
    (False, [10,10], "UNCERTAIN", "UNCERTAIN"),
    (True, [10,10], "EMPTY", "UNCERTAIN"),
    (False, [40,40], "EMPTY", "UNCERTAIN"),
])
def test_definitive_fusion_requires_localization_and_corroboration(ambiguous,center,occupancy,expected):
    f = {"status":"ABSENT","rationale":"rim evidence","observed_candidate_xy":[10,10]}
    assert hardware_status(f,{"occupancy":occupancy},{"ambiguous":ambiguous,"center_xy":center},60)[0] == expected


def test_occupancy_alone_cannot_promote_component_presence():
    assert hardware_status({"status":"UNCERTAIN","rationale":"identity unavailable"},
        {"occupancy":"OCCUPIED"},{"center_xy":[5,5],"ambiguous":False},50)[0] == "UNCERTAIN"


def test_unassessable_is_an_abstention_for_reviewed_absence():
    result = summarize([{"reviewed":"ABSENT","predicted":"NOT_ASSESSABLE"}])
    assert result["correct_definitive"] == 0 and result["abstentions"] == 1


def test_contract_rejects_duplicate_records():
    with pytest.raises(ValueError):
        verify_contract([{"component_id":"duplicate","final_status":"UNCERTAIN"}]*160)



def test_real_structural_search_recovers_offset_rim_and_respects_radius():
    from cadinspect.structural_matching import inspect_structure

    image = np.full((180, 180), 150, np.uint8)
    cv2.circle(image, (102, 90), 31, 70, -1)
    stencil = np.zeros_like(image)
    cv2.circle(stencil, (90, 90), 34, 1, -1)
    valid = np.ones_like(image, dtype=bool)
    def rims(radius):
        row = inspect_structure("bolt", image, stencil.astype(bool), valid, radius=radius)
        return [r for r in row.partial_rim_candidates if np.linalg.norm(np.subtract(r.center_xy, (102, 90))) < 4]
    assert rims(32)
    assert not rims(6)


def test_observed_candidate_must_pass_geometry_and_position():
    fusion = {"observed_candidate_xy": [112, 90]}
    assert candidate_center(fusion, {"center_xy": [100, 90], "ambiguous": False}, 100) == [112, 90]
    assert candidate_center(fusion, {"center_xy": [100, 90], "ambiguous": True}, 100) is None
    assert candidate_center(fusion, {"center_xy": [100, 90], "ambiguous": False}, 60) is None


def test_probe_round_trips_native_coordinates():
    image = np.full((150, 180), 150, np.uint8)
    center = [35.25, 110.75]
    result = probe_site(image, center, 45)
    assert result["center_native_xy"] == center
    assert np.add(result["crop_bounds"][:2], result["center_xy"]).tolist() == center


def test_conflicting_occupancy_at_two_centers_abstains():
    fusion = {"status": "ABSENT", "rationale": "rim evidence", "observed_candidate_xy": [12, 10]}
    status, reason = hardware_status(fusion, {"occupancy": "OCCUPIED"},
                                     {"center_xy": [10, 10], "ambiguous": False}, 60,
                                     {"occupancy": "EMPTY"})
    assert status == "UNCERTAIN"
    assert "conflicting" in reason


def test_prediction_is_deterministic_and_blind_with_optional_references(tmp_path, monkeypatch):
    from scripts import inspect_hybrid as cli

    read = cli.read
    opened = []
    def guarded_read(path):
        assert "annotation" not in path.name.casefold()
        opened.append(path.name)
        return read(path)
    monkeypatch.setattr(cli, "read", guarded_read)
    monkeypatch.setattr(cli, "OUT", tmp_path)
    cli.cv2.setNumThreads(4)
    cli.predict(reference=True)
    output = tmp_path/"inspection.json"
    first = output.read_bytes()
    records = read(output)["records"]
    assert len(records) == 160
    assert "reference_selection.json" in opened
    assert any(r["reference_assisted"]["supplementary_evidence"] for r in records)
    cli.predict(reference=True)
    assert output.read_bytes() == first

    original_is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda path:
                        path.name != "reference_selection.json" and original_is_file(path))
    opened.clear()
    cli.predict(reference=True)
    without = read(output)["records"]
    assert "reference_selection.json" not in opened
    assert all(r["reference_assisted"]["supplementary_evidence"] is None for r in without)
    for before, after in zip(records, without, strict=True):
        assert {k: v for k, v in before.items() if k != "reference_assisted"} == {
            k: v for k, v in after.items() if k != "reference_assisted"}
    nonhardware = [r for r in records if r["family"] not in cli.HARDWARE and r["cad_geometry"]["area_px"]]
    assert nonhardware
    for row in nonhardware:
        assert row["occupancy_evidence"] is None
        assert row["localization"]["center_xy"] is None
        assert row["final_status"] == row["evidence_provenance"]["classical_decision"]["status"]


def test_zero_area_contract_requires_not_assessable():
    records = [{"component_id": str(i), "final_status": "UNCERTAIN",
                "cad_geometry": {"area_px": 1}} for i in range(160)]
    records[0]["cad_geometry"]["area_px"] = 0
    with pytest.raises(ValueError, match="Zero-area status mismatch"):
        verify_contract(records)
    records[0]["final_status"] = "NOT_ASSESSABLE"
    verify_contract(records)
