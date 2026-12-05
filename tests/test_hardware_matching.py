import inspect

import cv2
import numpy as np

from cadinspect.hardware_matching import MatchConfig, descriptor, recognize, similarity
from scripts.match_hardware import discover


def sample(identifier, *, scale=1., angle=0., light=0, opening=False, valid=True):
    image = np.full((180, 180), 140, np.uint8)
    cv2.circle(image, (90,90), 31, 65 if opening else 205, -1)
    if not opening:
        for point in ((79,89),(88,77),(100,95),(94,107)):
            cv2.circle(image, point, 4, 65, -1)
    matrix = cv2.getRotationMatrix2D((90,90), angle, scale)
    image = cv2.warpAffine(image, matrix, (180,180), borderValue=140) + light
    evidence = descriptor(image,np.full(image.shape,valid), (90,90),68*scale)
    return {"id":identifier,"site_key":identifier,"photo_id":"photo","center":[100*len(identifier),0],
            "diameter":68*scale,"aspect":1.,"fill":.65,"family":"nut","name":"Hex nut M8",
            "provenance":"synthetic","descriptor":evidence}


def test_comparable_hardware_under_bounded_scale_rotation_and_lighting():
    a,b = sample("a"),sample("bb",scale=1.13,angle=15,light=19)
    comparison = similarity(a["descriptor"],b["descriptor"],MatchConfig())
    assert comparison["score"] > .82
    result = recognize(a,[b])
    assert result["occupancy"] == "OCCUPIED"
    assert result["exact_component"] is None


def test_opening_evidence_and_low_similarity_are_separate():
    a,b = sample("a",opening=True),sample("bb")
    result = recognize(a,[b])
    assert result["reference"]["score"] < .82
    assert result["occupancy"] != "OCCUPIED"
    assert recognize(a,[])["occupancy"] == "UNCERTAIN"


def test_self_incompatible_and_invalid_references_are_rejected():
    a = sample("a")
    refs = [a | {"id":"variant"},sample("bb") | {"family":"washer"},sample("ccc",valid=False)]
    result = recognize(a,refs)
    assert [r["reason"] for r in result["rejected"]] == [
        "same_physical_site","different_cad_family","insufficient_valid_appearance"]
    assert result["occupancy"] == "UNCERTAIN"


def test_equal_distinct_references_abstain():
    result = recognize(sample("a"),[sample("bb"),sample("ccc")])
    assert result["reason"] == "ambiguous_reference"


def test_discovery_can_run_with_no_annotation_io(monkeypatch):
    import scripts.match_hardware as cli
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected annotation or file read")
    monkeypatch.setattr(cli,"read",forbidden)
    assert list(inspect.signature(discover).parameters) == ["cases","shapes","predictions","photos","config"]
    rows, references, matches = discover({"example":{}},{},{},{},MatchConfig())
    assert rows[0]["reason"] == "no_geometry"
    assert references == []
    assert matches == {"example":{}}
