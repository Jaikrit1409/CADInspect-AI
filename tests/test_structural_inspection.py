"""Synthetic component and empty-site evidence tests. No dataset labels are assigned."""

import cv2
import numpy as np
import pytest

from cadinspect.component_taxonomy import ComponentFamily, classify_name
from cadinspect.schemas import InspectionStatus
from cadinspect.structural_matching import inspect_structure
from scripts.inspect_structural_components import dino_supplement


CENTER = (68, 63)


def fixture(style, state):
    photo = np.full((126, 136), 145, dtype=np.uint8)
    target = np.zeros_like(photo)
    cx,cy = CENTER
    angles = np.arange(6)*np.pi/3
    polygon = np.column_stack((cx+20*np.cos(angles),cy+20*np.sin(angles))).round().astype(np.int32)
    if style == "nut":
        cv2.fillConvexPoly(target,polygon,1)
    else:
        cv2.circle(target,CENTER,19,1,-1)
    if state == "present":
        if style == "nut":
            cv2.fillConvexPoly(photo,polygon,221)
            cv2.circle(photo,CENTER,8,36,-1)
        else:
            cv2.circle(photo,CENTER,19,220,-1)
            if style == "washer":
                cv2.circle(photo,CENTER,9,145,-1)
            else:
                cv2.rectangle(photo,(cx-9,cy-2),(cx+9,cy+2),62,-1)
    elif state == "hole":
        cv2.circle(photo,CENTER,9,40,-1)
    elif state != "blank":
        raise ValueError(state)
    return photo, target != 0


@pytest.mark.parametrize(("name","family"),[
    ("Bolts_M8_3",ComponentFamily.BOLT_OR_SCREW),
    ("Socket screw",ComponentFamily.BOLT_OR_SCREW),
    ("M10_nuts_5",ComponentFamily.NUT),
    ("hex nut style 1 gradeab_iso-7_BRep_1.021",ComponentFamily.NUT),
    ("Large_washer-3",ComponentFamily.WASHER),
    ("Side cover-1",ComponentFamily.COVER_PLATE),
    ("Box",ComponentFamily.ENCLOSURE),
    ("slanted_plate",ComponentFamily.UNKNOWN),
    ("nut washer kit",ComponentFamily.UNKNOWN),
])
def test_taxonomy_preserves_unknown_and_conflicting_names(name,family):
    assert classify_name(name) is family


@pytest.mark.parametrize(("style","expected_cue"),[
    ("bolt","bolt_head_candidate"),
    ("nut","polygonal_nut_candidate"),
    ("washer","concentric_washer_candidate"),
])
def test_synthetic_present_structures_have_family_specific_cues(style,expected_cue):
    photo, stencil = fixture(style,"present")
    row = inspect_structure(style,photo,stencil)
    assert row.cue_summary == "component_geometry"
    assert row.component_candidates[0].kind == expected_cue
    assert row.component_candidates[0].contour.center_xy == pytest.approx(CENTER,abs=1)
    assert not row.mounting_candidates
    assert row.status is InspectionStatus.UNCERTAIN
    if style in {"nut","washer"}:
        assert row.component_candidates[0].inner is not None
    else:
        assert "internal_drive_candidate" in row.component_candidates[0].cues


@pytest.mark.parametrize("style", ["bolt","nut","washer"])
def test_synthetic_missing_hardware_with_a_dark_mounting_opening(style):
    photo, stencil = fixture(style,"hole")
    row = inspect_structure(style,photo,stencil)
    assert not row.component_candidates
    assert row.cue_summary == "opening_geometry"
    assert row.mounting_candidates[0].kind == "mounting_opening_candidate"
    assert row.mounting_candidates[0].contour.center_xy == pytest.approx(CENTER,abs=1)
    assert row.status is InspectionStatus.UNCERTAIN


def test_flat_empty_scene_is_insufficient_not_a_mounting_opening():
    photo, stencil = fixture("bolt","blank")
    row = inspect_structure("bolt",photo,stencil)
    assert row.cue_summary == "insufficient_edges"
    assert not row.component_candidates and not row.mounting_candidates


def test_lighting_and_projective_ellipse_circular_hardware():
    photo = np.tile(np.linspace(78,144,136,dtype=np.uint8),(126,1))
    glyph = np.zeros_like(photo)
    cv2.ellipse(glyph,CENTER,(25,15),18,0,360,1,-1)
    photo[glyph!=0] = np.minimum(photo[glyph!=0].astype(np.int16)+76,255)
    altered = np.clip(photo.astype(float)*.72+36,0,255).astype(np.uint8)
    row = inspect_structure("bolt",altered,glyph!=0)
    assert row.component_candidates
    assert .45 <= row.component_candidates[0].contour.axis_ratio < .83


def test_partial_occlusion_does_not_become_an_empty_mounting_site():
    photo, stencil = fixture("bolt","present")
    photo[35:94,65:107] = 145
    row = inspect_structure("bolt",photo,stencil,radius=9)
    assert row.status is InspectionStatus.UNCERTAIN
    assert not row.mounting_candidates
    assert row.boundary is None or row.boundary.weakest_quadrant_coverage < .60


def test_invalid_alpha_blocks_geometry_and_fully_invalid_is_not_assessable():
    photo, stencil = fixture("nut","present")
    rgba = np.dstack([photo]*3+[np.full(photo.shape,255,dtype=np.uint8)])
    rgba[:,:CENTER[0],3] = 0
    row = inspect_structure("nut",rgba,stencil)
    assert row.cue_summary == "invalid_target_support"
    assert .35 < row.alpha_valid_fraction < .65
    assert not row.component_candidates and not row.mounting_candidates
    rgba[:,:,3] = 0
    assert inspect_structure("nut",rgba,stencil).status is InspectionStatus.NOT_ASSESSABLE


def test_small_and_disconnected_targets_keep_native_stencil_without_forcing_geometry():
    photo, _ = fixture("nut","present")
    stencil = np.zeros_like(photo,dtype=bool)
    stencil[24:27,36:39] = True
    stencil[36:39,24:27] = True
    row = inspect_structure("nut",photo,stencil)
    assert row.cue_summary == "insufficient_resolution"
    assert len(row.expected.regions) == 2 and row.expected.area_px == 18
    for x,y in ((32,32),(52,52),(72,72),(92,92)):
        stencil[y:y+8,x:x+8] = True
    row = inspect_structure("nut",photo,stencil)
    assert row.cue_summary == "fragmented_anchor"
    assert len(row.expected.regions) == 6


def test_repeated_equal_geometry_is_ambiguous():
    photo = np.full((120,150),120,dtype=np.uint8)
    mask = np.zeros_like(photo)
    cv2.circle(mask,(75,60),15,1,-1)
    for x in (55,95):
        cv2.circle(photo,(x,60),15,210,-1)
    row = inspect_structure("bolt",photo,mask!=0)
    assert row.cue_summary == "ambiguous_hardware" and row.ambiguous
    assert len(row.component_candidates) == 2


def test_plate_and_enclosure_extract_boundaries_and_corners_but_unknown_stays_generic():
    photo = np.full((180,180),55,dtype=np.uint8)
    mask = np.zeros_like(photo)
    polygon = np.array([[32,35],[151,31],[148,145],[40,151]],dtype=np.int32)
    cv2.fillConvexPoly(mask,polygon,1)
    photo[mask!=0] = 187
    for x,y in ((55,55),(125,56),(58,125),(126,121)):
        cv2.circle(photo,(x,y),5,46,-1)
    plate = inspect_structure("Side cover",photo,mask!=0)
    assert plate.cue_summary == "outline_support"
    assert len(plate.structural_lines_xyxy)>=3 and len(plate.structural_corners_xy)>=3
    assert len(plate.mounting_candidates)>=3
    enclosure = inspect_structure("Box",photo,mask!=0)
    assert enclosure.structural_lines_xyxy and enclosure.structural_corners_xy
    unknown = inspect_structure("slanted plate",photo,mask!=0)
    assert unknown.family is ComponentFamily.UNKNOWN and unknown.boundary is not None
    assert not unknown.mounting_candidates and not unknown.component_candidates


@pytest.mark.parametrize(("patches","radius","reject"),[
    (2,2,"insufficient_target_patch_support"),
    (3,0,"no_bounded_patch_search"),
    (3,1,None),
])
def test_dino_is_optional_and_rejects_inadequate_spatial_support(patches,radius,reject):
    assert dino_supplement(None,448,3) is None
    record = {"resolutions":[{"input_cap":448,"cad_to_photo":{
        "reference_target_patches":patches,"search_target_patches":patches,
        "spatial_at_best":{"comparable_patches":patches}, "available_patch_radius":radius,
        "global_cosine":.8,"masked_cosine":.6,"displacement_native_xy":[0,0],
    }}]}
    result = dino_supplement(record,448,3)
    assert result["spatial_rejection"] == reject
    assert bool(result["spatial"]) == (reject is None)


def test_structural_cli_evidence_without_optional_sources(tmp_path,monkeypatch):
    import json
    from pathlib import Path

    from PIL import Image

    from scripts.inspect_structural_components import main

    settings = Path(__file__).resolve().parents[1] / "configs/structural_inspection.json"
    monkeypatch.chdir(tmp_path)
    review = tmp_path/"review"
    review.mkdir()
    photo, mask = fixture("bolt","hole")
    ys,xs = np.nonzero(mask)
    x,y,u,v = int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1
    Image.fromarray(np.repeat(photo[:,:,None],3,axis=2)).save(review/"photo.png")
    Image.fromarray(np.ones(mask.shape,dtype=bool)).save(review/"valid.png")
    Image.fromarray(mask[y:v,x:u]).save(review/"expected.png")
    (review/"review_index.json").write_text(json.dumps({"entries":[{
        "component_id":"demo--001","name":"bolt","search_bbox_xyxy_exclusive":[0,0,136,126],
        "expected_bbox_xyxy_exclusive":[x,y,u,v],
        "native":{"real_context":"photo.png","valid_alpha":"valid.png","expected_mask":"expected.png"},
    }]}),encoding="utf-8")
    out = tmp_path/"outputs/evidence"
    assert main(["--review",str(review),"--settings",str(settings),"--output",str(out)]) == 0
    report = json.loads((out/"structural_evidence.json").read_text(encoding="utf-8"))
    row = report["cases"][0]
    assert row["dino_supplement"] is None
    assert row["optional_real_reference_evidence"] is None
    assert row["structural_evidence"]["cue_summary"] == "opening_geometry"
    assert row["structural_evidence"]["mounting_candidates"]
    with Image.open(out/row["overlay"]) as overlay_image:
        assert overlay_image.size == (136,126)
