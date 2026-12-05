"""Synthetic evidence checks; no pilot labels influence model settings."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from cadinspect.evidence_fusion import fuse
from cadinspect.mounting_rims import evaluate_rim, partial_rims
from cadinspect.schemas import InspectionStatus
from cadinspect.structural_matching import inspect_structure
from scripts.fuse_mounting_evidence import evaluation, validate_annotations
from tests.test_structural_inspection import fixture


def arc_fixture(axes=(22,22), angle=0, low_light=False):
    image = np.full((122,134),92 if low_light else 153,np.uint8)
    center=(68,62)
    cv2.ellipse(image,center,axes,angle,0,360,56 if low_light else 57,-1)
    edges=np.zeros_like(image)
    cv2.ellipse(edges,center,axes,angle,15,270,1,1)
    return image,edges!=0,np.ones_like(edges,dtype=bool),center


@pytest.mark.parametrize(("axes","angle","low_light"),[((22,22),0,False),((26,16),27,True)])
def test_partial_circular_and_perspective_elliptical_rims(axes,angle,low_light):
    image,edges,valid,center=arc_fixture(axes,angle,low_light)
    diameter=2*np.sqrt(axes[0]*axes[1])
    candidates=partial_rims(image,valid,edges,center,diameter,20)
    assert candidates
    match=min(candidates,key=lambda r:np.linalg.norm(np.array(r.center_xy)-center))
    assert match.center_xy == pytest.approx(center,abs=3)
    assert .40 < match.edge_coverage < .98
    assert match.radial_step > 8 and match.center_minus_context < -10


def test_low_resolution_and_invalid_alpha_withhold_rim_evidence():
    image,edges,valid,center=arc_fixture()
    assert not partial_rims(image,valid,edges,center,9,16)
    valid[:,:center[0]]=False
    assert not partial_rims(image,valid,edges,center,44,9)


def example(state):
    photo,mask=fixture("bolt",state)
    structure=inspect_structure("bolt",photo,mask,radius=22)
    return {"component_id":"synthetic", "structure":structure,"origin":(100,200),
            "expected_bbox_xyxy_exclusive":(149,244,188,283),
            "registration":{"approximate":True,"held_out_rmse_px":3.}}


def test_installed_geometry_without_optional_dino_or_reference():
    prediction=fuse(example("present"))
    assert prediction["status"] is InspectionStatus.PRESENT
    assert prediction["observed_candidate_xy"]==pytest.approx((168,263),abs=2)


def opening_cue():
    image,edges,valid,center=arc_fixture()
    distance=cv2.distanceTransform((~edges).astype(np.uint8),cv2.DIST_L2,3)
    result=evaluate_rim(image,valid,distance,center,(22,22),0,center,51,22)
    assert result is not None
    return result


def test_empty_mounting_site_and_conflicting_candidate():
    row=example("blank")
    rim=opening_cue()
    row["structure"]=replace(row["structure"],partial_rim_candidates=(rim,))
    result=fuse(row)
    assert result["status"] is InspectionStatus.ABSENT
    assert result["localization_quality"]=="candidate only; approximate alignment"
    occupied=example("present")
    occupied["structure"]=replace(occupied["structure"],partial_rim_candidates=(replace(rim,center_xy=(85,62)),))
    assert fuse(occupied)["status"] is InspectionStatus.UNCERTAIN


def test_appearance_anomaly_alone_and_low_information_abstain():
    row=example("blank")
    row["real_reference"]={"localized_change_fraction":.95}
    decision=fuse(row)
    assert decision["status"] is InspectionStatus.UNCERTAIN
    assert decision["contradictory_evidence"]
    row["structure"]=replace(row["structure"],partial_rim_candidates=(opening_cue(),),alpha_valid_fraction=.6)
    assert fuse(row)["status"] is InspectionStatus.UNCERTAIN


def test_abstentions_are_separate_from_wrong_definitive_predictions():
    decisions=[{"component_id":str(i),"status":status,"rationale":"test"} for i,status in enumerate(
        ("ABSENT","UNCERTAIN","PRESENT","UNCERTAIN","UNCERTAIN","UNCERTAIN"))]
    labels={str(i):{"status":status} for i,status in enumerate(
        ("ABSENT","PRESENT","ABSENT","PRESENT","UNCERTAIN","UNCERTAIN"))}
    result=evaluation(decisions,labels)
    assert (result["correct"],result["false_positive"],result["false_negative"],
            result["abstentions_on_definitive_labels"])==(3,1,0,2)


def test_annotation_validation_requires_frozen_ids_and_preserves_notes():
    statuses=("ABSENT","ABSENT","PRESENT","PRESENT","UNCERTAIN","UNCERTAIN")
    rows=[{"component_id":f"synthetic--{i:03d}","status":status,"visible_evidence":"mock",
           "reviewer":"mock","verification_source":"mock","annotation_notes":"approximate center only",
           "occlusion":None,"observed_mounting_site_center_xy":None,
           "observed_component_bbox_xyxy_exclusive":None} for i,status in enumerate(statuses)]
    template={"coordinate_convention":"xy","allowed_statuses":[s.value for s in InspectionStatus],
              "entries":[{**r,"status":None} for r in rows]}
    data={**template,"entries":rows}
    validated=validate_annotations(data,template)
    assert validated["synthetic--001"]["annotation_notes"]=="approximate center only"
    assert validated["synthetic--001"]["observed_mounting_site_center_xy"] is None
    with pytest.raises(ValueError,match="unexpected"):
        validate_annotations({**data,"entries":[{**rows[0],"component_id":"wrong"},*rows[1:]]},template)
