from types import SimpleNamespace

from scripts.grounding_dino_absence import CLASSICAL_WARNING, classify_pair, decide, qualifies, stable_opening


def pair(a, b):
    return {"ambiguous": True, "best": {"bbox": a}, "runner_up": {"bbox": b}}


def test_duplicate_geometry_and_neighbor_guard():
    a, b = [0, 0, 100, 100], [5, 2, 105, 102]
    assert classify_pair(pair(a,b),100,[51,50],[51,50],[])["kind"] == "duplicate_same_site"
    assert classify_pair(pair(b,a),100,[51,50],[51,50],[])["kind"] == "duplicate_same_site"
    assert classify_pair(pair(a,b),100,[51,50],None,[])["kind"] == "unresolved_opening_agreement"
    assert classify_pair(pair(a,b),100,[52,50],[50,50],[[50,50]])["kind"] == "competing_neighbor"


def test_distinct_and_nested_boxes_remain_unresolved():
    a = [0,0,100,100]
    assert classify_pair(pair(a,[28,0,128,100]),100,[50,50],[50,50],[])["kind"] == "competing_or_unresolved_geometry"
    assert classify_pair(pair(a,[20,20,80,80]),100,[50,50],[50,50],[])["kind"] == "nested_or_different_structure"


def test_existing_exact_opening_thresholds_and_stability():
    values = dict(edge_coverage=.39, coverage_sectors=[1]*5+[0]*3, longest_run_fraction=.15,
                  radial_consistency=.69, center_minus_context=-12, radial_step=9, inner_edge_coverage=.50)
    assert qualifies(SimpleNamespace(**values))
    assert not qualifies(SimpleNamespace(**(values | {"center_minus_context":-11.99})))
    passed = {"bounded_opening":True,"parts":[]}
    failed = {"bounded_opening":False,"parts":[]}
    assert stable_opening([passed]*4+[failed])
    assert not stable_opening([failed]+[passed]*4)
    assert not stable_opening([passed]*4+[failed | {"parts":["occupied cue"]}])


def test_absence_requires_corroboration_and_respects_visibility_and_conflicts():
    r={"family":"bolt_or_screw","validity":{"target_fraction":1.}}
    a={"state":"associated","shared_neighbor_anchors":[]}
    o={"associated":{"stable_vote":"EMPTY","readings":[{"occupancy":"EMPTY"}]}}
    ev={"target_alpha_fraction":1.,"bounded_opening":True,"fusion":{"contradictory_evidence":[]}}
    dup={"kind":"duplicate_same_site"}
    def result(row=r, assoc=a, occupancy=o, evidence=ev, stable=True, baseline="UNCERTAIN", resolve=True):
        return decide(row,assoc,occupancy,evidence,stable,dup,baseline,resolve)[0]
    assert result() == "ABSENT"
    assert result(evidence=None) == "UNCERTAIN"
    assert result(stable=False) == "UNCERTAIN"
    assert result(assoc=a | {"state":"no_qualified_candidate"}) == "UNCERTAIN"
    assert result(evidence=ev | {"target_alpha_fraction":.84}) == "UNCERTAIN"
    assert result(evidence=ev | {"bounded_opening":False}) == "UNCERTAIN"
    assert result(occupancy=o | {"guarded":{"readings":[{"occupancy":"OCCUPIED"}]}}) == "UNCERTAIN"
    warning = ev | {"fusion":{"contradictory_evidence":[CLASSICAL_WARNING]}}
    assert result(evidence=warning) == "ABSENT"
    assert result(evidence=warning, resolve=False) == "UNCERTAIN"
    assert result(baseline="PRESENT", evidence=None) == "PRESENT"
