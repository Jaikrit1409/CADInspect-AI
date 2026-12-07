from scripts.grounding_dino_association import associate, decide, occupancy_consensus, oracle_center


SITE = {"state": "eligible", "guarded_xy": [100, 100], "footprint_wh": [100, 100]}


def box(key, xy, width, scale, label, **changes):
    x, y = xy
    return {"id": key, "box_native_xyxy": [x-width/2, y-width/2, x+width/2, y+width/2],
            "center_xy": xy, "label": label, "scale": scale, "valid_fraction": 1.,
            "crop_coverage": .15, "rejections": []} | changes


def old(*candidates):
    return {"automatic_xy": None, "crop_states": {"one": "completed", "two": "completed"},
            "candidates": candidates}


def test_nested_boxes_associate_without_merging_physical_identities():
    a = box("a", [103, 101], 50, "tight", "bolt")
    b = box("b", [104, 102], 91, "wide", "washer")
    result = associate(SITE, old(a,b), [])
    assert result == associate(SITE, old(b,a), []) | {"candidates": result["candidates"]}
    assert result["associated_xy"] == [103.5, 101.5]
    group, = result["groups"]
    assert group["labels"] == ["bolt", "washer"]
    assert group["nested_pairs"][0]["physical_identity"] == "unresolved"
    assert result["candidates"][0]["box_native_xyxy"] == a["box_native_xyxy"]


def test_overlapping_distinct_sites_remain_ambiguous_and_oracle_stays_separate():
    left = box("a", [85, 100], 90, "tight", "hole")
    right = box("b", [122, 100], 90, "wide", "hole")
    result = associate(SITE, old(left,right), [])
    assert result["state"] == "ambiguous" and result["associated_xy"] is None
    assert result["C_xy"] == SITE["guarded_xy"]
    assert oracle_center(result,[125,100]) == [122,100]
    assert result["associated_xy"] is None


def test_wrong_neighbor_broad_and_invalid_boxes_do_not_move_guard():
    wrong = box("wrong", [143,100], 80, "tight", "bolt")
    plate = box("plate", [100,100], 190, "medium", "hole", crop_coverage=.89,
                rejections=["footprint_dimensions"])
    invalid = box("invalid", [100,100], 80, "wide", "bolt", valid_fraction=.60)
    result = associate(SITE, old(wrong,plate,invalid), [("other",[145,100])])
    assert result["C_xy"] == SITE["guarded_xy"] and result["groups"] == []
    reasons = {r["id"]:r["association_exclusions"] for r in result["candidates"]}
    assert reasons["wrong"] == ["closer_distinct_guarded_hardware"]
    assert "whole_crop" in reasons["plate"] and "alpha_invalid" in reasons["invalid"]
    assert associate(SITE, old(), [])["B_xy"] == SITE["guarded_xy"]


def test_stability_and_final_abstention():
    def readings(*votes):
        return occupancy_consensus([{"occupancy": vote, "nominal_diameter_px": 100} for vote in votes])

    row = {"final_status": "UNCERTAIN", "validity": {"target_fraction": 1.}}
    association = {"state": "associated", "shared_neighbor_anchors": [], "associated_xy": [100,100]}
    stable = readings("OCCUPIED","OCCUPIED","OCCUPIED","OCCUPIED","UNCERTAIN")
    conflict = readings("OCCUPIED","OCCUPIED","OCCUPIED","OCCUPIED","EMPTY")
    assert conflict["stable_vote"] == "UNCERTAIN"
    hardware = {"family_compatible": True, "exact_identity_supported": False, "structural_fusion": {}}
    assert "identity" in decide(row, association, {"associated": stable}, hardware)[1]
    assert "conflicts" in decide(row, association, {"associated": stable, "guarded": readings("EMPTY")}, hardware)[1]
    assert decide(row, {"state": "no_qualified_candidate"}, {}, hardware)[0] == "UNCERTAIN"
    assert decide(row | {"final_status":"NOT_ASSESSABLE"}, association, {}, hardware)[0] == "NOT_ASSESSABLE"


def test_stable_empty_requires_structural_corroboration():
    row = {"final_status": "UNCERTAIN", "validity": {"target_fraction": 1.}}
    a = {"state": "associated", "shared_neighbor_anchors": [], "associated_xy": [100,100]}
    probe = {"stable_vote": "EMPTY", "center_vote": "EMPTY", "readings": [{"nominal_diameter_px": 100}]}
    structural = {"status": "ABSENT", "observed_candidate_xy": [99,100], "rationale": "opening cue"}
    assert decide(row,a,{"associated":probe},{"structural_fusion":{}})[0] == "UNCERTAIN"
    assert decide(row,a,{"associated":probe},{"structural_fusion":structural})[0] == "ABSENT"
