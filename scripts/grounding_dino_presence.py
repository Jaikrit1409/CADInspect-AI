"""Step 7F.5C, offline CAD-conditioned presence and instance correspondence."""
from collections import Counter
from dataclasses import asdict
from math import dist, sqrt
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cadinspect.features import visual_features
from cadinspect.hardware_matching import MatchConfig
from cadinspect.structural_features import observe_contours
from cadinspect.structural_matching import StructuralConfig, inspect_structure
from scripts.evaluate_grounding_dino_pilot import read
from scripts.grounding_dino_smoke import ROOT, peak_working_set, write_json
from scripts.inspect_hybrid import RAW, alpha, pixels, region_data, window

OUT = ROOT/"outputs/step7f/presence_recovery"
ASSOC = OUT.parent/"association"
CONFIG = {"position_fraction": .15, "min_alpha": .85, "min_boundary_coverage": .62,
          "min_quadrant_coverage": .45, "contour_diameter_range": [.72,1.32],
          "reference_thresholds": asdict(MatchConfig()), "new_model_forwards":0}
MODES = ("A_frozen", "B_interface", "C_geometry", "D_features", "E_combined")
REQUIRED_CUES = {"bolt_or_screw": {"external_polygonal_drive_candidate", "internal_drive_candidate"},
                 "nut": {"central_bore_candidate"}, "washer": {"concentric_centers"}}


def reference_support(references):
    """Accept only distinct, verified physical-reference evidence with a decisive margin."""
    cfg = CONFIG["reference_thresholds"]
    rows = sorted((x for x in references if x.get("verified_identity") and x.get("independent_capture")
                   and not x.get("same_target")), key=lambda r: (-r["score"],r["id"]))
    if not rows or rows[0]["score"] < cfg["min_similarity"]:
        return "unavailable"
    best = rows[0]
    if not best["matches_expected"]:
        return "conflict"
    if any(not x["matches_expected"] and best["score"]-x["score"] < cfg["ambiguity_gap"] for x in rows[1:]):
        return "conflict"
    if len(rows)>1 and best["score"]-rows[1]["score"] < cfg["ambiguity_gap"]:
        return "unresolved"
    return "supported"


def compatibility(geometry, references, occupied, shared):
    source = reference_support(references)
    family = bool(geometry and geometry["family_geometry_supported"])
    if source == "conflict" or (geometry and geometry.get("verified_identity_conflict")):
        return "conflicting_identity"
    if shared or source == "unresolved":
        return "unresolved_identity"
    if family and source == "supported":
        return "supported_expected_correspondence"
    if family:
        return "compatible_visible_family"
    if occupied:
        return "occupied_unidentified"
    return "evidence_unavailable"


def decide(baseline, association, visibility, occupied, evidence, occupancy_conflict=False):
    """Use freshly computed correspondence; never consume the old exact-identity flag."""
    if baseline in {"ABSENT","NOT_ASSESSABLE","PRESENT"}:
        return baseline, "Existing disposition preserved."
    if association != "associated":
        return "UNCERTAIN", "No unique associated mounting location."
    if not visibility:
        return "UNCERTAIN", "Sufficient native contour visibility is unverified."
    if not occupied or occupancy_conflict:
        return "UNCERTAIN", "Stable nonconflicting OCCUPIED evidence is required."
    if evidence != "supported_expected_correspondence":
        return "UNCERTAIN", f"Expected component correspondence unavailable ({evidence})."
    return "PRESENT", "Visible compatible geometry and verified distinct reference support expected correspondence."


def mask_geometry(full_mask, dominant_mask):
    """Return silhouette choices and preserve all original islands."""
    if not full_mask.any() or not dominant_mask.any():
        return None
    fraction = float(dominant_mask.sum()/full_mask.sum())
    return {"total_pixels":int(full_mask.sum()), "dominant_pixels":int(dominant_mask.sum()),
            "dominant_fraction":fraction}


def contour_diagnostics(contours, anchor, diameter):
    return sorted(({"center_crop_xy": c.center_xy, "center_distance_px": dist(anchor,c.center_xy),
                    "diameter_ratio": c.diameter_px/diameter, "vertices": c.vertices,
                    "axis_ratio": c.axis_ratio, "alpha_valid_fraction": c.valid_fraction,
                    "polygonal": c.polygonal} for c in contours),
                  key=lambda c: c["center_distance_px"])


def orientation_overlap(cad_fields, cad_points, photo_fields, photo_points):
    histograms = []
    for field, points in ((cad_fields, cad_points), (photo_fields, photo_points)):
        angles = [float(field.orientation[y,x]) % np.pi for x,y in points
                  if field.valid[y,x] and field.magnitude[y,x] > 0]
        if not angles:
            return None
        histograms.append(np.histogram(angles,bins=9,range=(0,np.pi))[0]/len(angles))
    return float(np.sqrt(histograms[0]*histograms[1]).sum())


def compat_geometry(tile, cad_tile, full, mask, point, bounds, footprint, name, family, structural):
    valid = alpha(tile)
    fields = visual_features(tile, valid)
    evidence = inspect_structure(name, tile, mask, valid, config=structural)
    diameter = sqrt(footprint[0]*footprint[1])
    x,y = bounds[:2]
    anchor = (point[0]-x,point[1]-y)
    contours = observe_contours(fields.edges,fields.gray,fields.valid,max(4,.22*diameter))
    expected, _ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    expected = max(expected,key=cv2.contourArea)
    cad_fields = visual_features(cad_tile,alpha(cad_tile))
    perimeter = cv2.arcLength(expected,True)
    expected_shape = cv2.approxPolyDP(expected,.032*perimeter,True)
    shape_rows = []
    for contour in contours:
        distance = dist(anchor,contour.center_xy)
        ratio = contour.diameter_px/diameter
        if distance > CONFIG["position_fraction"]*diameter or not .22 <= ratio <= 1.32:
            continue
        outline = np.asarray(contour.outline_xy,dtype=np.int32)
        loss = float(cv2.matchShapes(expected,outline,cv2.CONTOURS_MATCH_I1,0))
        if not np.isfinite(loss) or loss > 1e9:
            loss = None
        angle_overlap = orientation_overlap(cad_fields,expected[:,0],fields,outline)
        shape_rows.append(asdict(contour) | {"native_center_xy":[contour.center_xy[0]+x,contour.center_xy[1]+y],
                                            "center_distance_px":distance, "diameter_ratio":ratio,
                                            "shape_i1":loss,"orientation_histogram_overlap":angle_overlap})
    compatible = [p for p in evidence.component_candidates
                  if REQUIRED_CUES.get(family,set()) & set(p.cues)
                  and dist(p.contour.center_xy,anchor) <= CONFIG["position_fraction"]*diameter]
    boundary = evidence.boundary
    stencil = mask_geometry(full,mask)
    geometry_guard = stencil is not None and stencil["dominant_fraction"] >= structural.min_dominant_fraction
    visible = (evidence.alpha_valid_fraction is not None and evidence.alpha_valid_fraction>=CONFIG["min_alpha"]
               and any(p.contour.valid_fraction>=CONFIG["min_alpha"] for p in compatible))
    return {"crop_native_xyxy":bounds, "stencil":stencil,
            "expected_contour_vertices":len(expected_shape), "expected_contour_convex":bool(cv2.isContourConvex(expected_shape)),
            "expected_outline_xy":expected_shape[:,0].tolist(),
            "observed_contours":shape_rows, "nearest_closed_contours":contour_diagnostics(contours,anchor,diameter)[:8],
            "structural_candidates":[asdict(c) for c in evidence.component_candidates],
            "compatible_parts":[asdict(c) for c in compatible], "structural_ambiguity":evidence.ambiguous,
            "alpha_valid_fraction":evidence.alpha_valid_fraction, "boundary":asdict(boundary) if boundary else None,
            "partial_edge_orientation_overlap":orientation_overlap(cad_fields,expected[:,0],fields,
                                                                   boundary.observed_edge_xy) if boundary else None,
            "family_geometry_supported":bool(geometry_guard and compatible and visible and not evidence.ambiguous and boundary
                                             and not boundary.ambiguous
                                             and boundary.coverage >= CONFIG["min_boundary_coverage"]
                                             and boundary.weakest_quadrant_coverage >= CONFIG["min_quadrant_coverage"]),
            "visibility_candidate":bool(visible),
            "alignment":"Native expected stencil at automatic center; existing bounded edge translation. Shape I1 is rotation/scale invariant and does not imply pose recovery."}


def audit_features(key, references, cached):
    modes = {}
    for mode,data in (references.get(key) or {}).items():
        modes[mode] = ({k:data[k] for k in ("reference","same_photo","cross_photo","rejected","reason")}
                       if data is not None else None)
    resolutions = [{k:x[k] for k in ("input_cap","patch_grid_hw","native_context_origin_xy","cad_to_photo")}
                   for x in cached.get(key,{}).get("resolutions",[])]
    return {"template_modes":modes,"dinov2_cached":resolutions,"verified_distinct_references":[],
            "limitation":"Cached CAD-mask-weighted similarity and automatic reference scores are diagnostics. No verified distinct component-reference identity or associated-crop encoding was supplied."}

def render(folder,key,tile,cad,mask,geometry):
    """Keep the photograph and the expected stencil in separate native-sampled panels."""
    photo = Image.fromarray(tile).convert("RGB")
    expected = Image.fromarray(cad).convert("RGB")
    component = Image.new("RGB",expected.size)
    component.paste(expected,mask=Image.fromarray(mask.astype(np.uint8)*255))
    pen = ImageDraw.Draw(photo)
    for c in geometry["observed_contours"]:
        outline = c["outline_xy"]
        pen.line([tuple(p) for p in outline]+[tuple(outline[0])],fill="#ffc059",width=2)
    for x,y in (geometry["boundary"] or {}).get("observed_edge_xy",()):
        pen.point((x,y),fill="#ffc059")
    photo = Image.composite(photo,Image.fromarray(tile).convert("RGB"),
                            Image.fromarray(alpha(tile).astype(np.uint8)*255))
    pen = ImageDraw.Draw(expected)
    outline = [tuple(p) for p in geometry["expected_outline_xy"]]
    pen.line(outline+[outline[0]],fill="#64e9d5",width=2)
    canvas = Image.new("RGB",(photo.width*3,photo.height+20))
    for n,(label,image) in enumerate((("Native photo contours",photo),("CAD context",expected),("Original stencil pixels",component))):
        canvas.paste(image,(n*photo.width,20))
        ImageDraw.Draw(canvas).text((n*photo.width+4,3),label,fill="white")
    canvas.save(folder/f"{key}.png")


def evaluate(decisions):
    reviewed={x["component_id"]:x["status"] for x in read(ROOT/"outputs/step7c/annotation/reviewed_annotations.json")["entries"]
              if x["status"] and x["component_id"] in decisions}
    positives = [k for k,v in reviewed.items() if v=="PRESENT"]
    negatives = [k for k,v in reviewed.items() if v=="ABSENT"]
    controls = [k for k,v in reviewed.items() if v=="UNCERTAIN"]
    if (len(positives),len(negatives),len(controls))!=(4,2,2):
        raise ValueError("Unexpected development cohort")
    metrics={}
    for mode in MODES:
        rows=[(reviewed[k],decisions[k]["variants"][mode]["status"]) for k in positives+negatives]
        metrics[mode]={"correct_present":sum(a==b=="PRESENT" for a,b in rows),
                       "incorrect_present":sum(a=="ABSENT" and b=="PRESENT" for a,b in rows),
                       "correct_definitive":sum(a==b for a,b in rows),
                       "incorrect_definitive":sum(a!=b and b in {"PRESENT","ABSENT"} for a,b in rows),
                       "abstentions":sum(b not in {"PRESENT","ABSENT"} for _,b in rows),
                       "controls":{k:decisions[k]["variants"][mode]["status"] for k in controls},
                       "unreviewed":dict(Counter(row["variants"][mode]["status"] for k,row in decisions.items()
                                                 if k not in reviewed))}
    result=metrics[MODES[-1]]
    return {"reviewed":{k:decisions[k] | {"reviewed_status":v} for k,v in reviewed.items()},
            "metrics":metrics, "presence_gate":result["correct_present"]>=2 and result["incorrect_present"]==0
            and set(result["controls"].values())=={"UNCERTAIN"},
            "overall_gate":result["correct_definitive"]>=4 and result["incorrect_definitive"]==0
            and set(result["controls"].values())=={"UNCERTAIN"}}


def main():
    started=perf_counter()
    overlays=OUT/"overlays"
    overlays.mkdir(parents=True,exist_ok=True)
    write_json(OUT/"experiment_config.json",CONFIG)
    write_json(OUT/"identity_dependency_audit.json",{
        "removed_dependency":"Frozen identity_evidence.expected_component_supported was derived from prior hybrid PRESENT.",
        "replacement":"Independent observed contour geometry, expected CAD geometry and verified distinct reference evidence.",
        "states":["evidence_unavailable","occupied_unidentified","compatible_visible_family",
                  "supported_expected_correspondence","conflicting_identity","unresolved_identity"],
        "semantics":"Expected visible instance correspondence is distinct from exact part specification and physical dimensions.",
        "reference_rules":"Require a separately verified identity and independent capture. Same-target crops and altered copies cannot qualify.",
        "variant_definitions":{"A_frozen":"Frozen disposition","B_interface":"New interface without visual evidence",
                               "C_geometry":"CAD-conditioned native geometry only","D_features":"Available cached visual features and reference evidence only",
                               "E_combined":"Geometry plus verified visual correspondence"}})
    assignments=read(ASSOC/"site_associations.json")
    occupancy=read(ASSOC/"occupancy_comparison.json")["cases"]
    frozen=read(ASSOC/"experimental_decisions.json")
    prior_absence=read(OUT.parent/"absence_recovery/experimental_decisions.json")
    inventory=read(OUT.parent/"native_localization/case_inventory.json")
    records={r["component_id"]:r for r in read(ROOT/"outputs/step7d/hybrid_corrected/inspection.json")["records"]}
    g={(x["assembly"],x["stencil"]):x for x in read(ROOT/"outputs/step7d/dominant_stencil/region_inventory.json")["entries"]}
    assemblies={a["id"]:a for a in read(ROOT/"configs/dataset_manifest.json")["assemblies"]}
    match_refs=read(ROOT/"outputs/step7d/hardware_matching/reference_selection.json")
    dino={r["component_id"]:r for r in read(ROOT/"outputs/step7a/dinov2/pilot_results.json")["cases"]}
    structural=StructuralConfig(**read(ROOT/"configs/structural_inspection.json")["structural"])
    geometry, features, nested, decisions = {}, {}, {}, {}
    order=sorted(assignments,key=lambda k:(k!="TestCase2--028",k))
    for key in order:
        a=assignments[key]
        row=records[key]
        feat=features[key]=audit_features(key,match_refs,dino)
        site=inventory[key]
        geom=None
        point=a["associated_xy"] or a["guarded_xy"]
        source="associated" if a["associated_xy"] else "guarded_fallback" if point else "unavailable"
        if site["state"]=="eligible":
            assembly, number=row["assembly_id"], row["stencil_value"]
            card=assemblies[assembly]
            photo=pixels(RAW/row["photo_path"])
            cad=pixels(RAW/card["cad"])
            labels=pixels(RAW/card["mask"])
            labels=labels if labels.ndim==2 else labels[...,0]
            full=labels==number
            extraction=g[assembly,number]
            regions, ranked=region_data(full,extraction)
            dominant=np.isin(regions,[ranked[i-1][0] for i in extraction["clusters"][0]["region_ids"]])
            wh=site["footprint_wh"]
            bounds=window(point,max(40,round(sqrt(wh[0]*wh[1]))),row["image_size_wh"])
            x,y,u,v=bounds
            dx,dy=np.subtract(point,a["guarded_xy"])
            shift=np.float64([[1,0,round(dx)-x],[0,1,round(dy)-y]])
            size=(u-x,v-y)
            warp=lambda frame:cv2.warpAffine(frame,shift,size,flags=cv2.INTER_NEAREST)
            tile=photo[y:v,x:u]
            cad_tile=warp(cad)
            expected=warp(dominant.astype(np.uint8))!=0
            geom=compat_geometry(tile,cad_tile,full,expected,point,bounds,wh,row["name"],row["family"],structural)
            geom.update(localization_source=source, footprint_wh=wh,
                        region_count=site["stencil_region_count"],native_translation_xy=[round(dx),round(dy)])
            render(overlays,key,tile,cad_tile,warp(full.astype(np.uint8))!=0,geom)
        geometry[key]=geom
        probes=occupancy.get(key,{})
        occupied=(probes.get("associated_fallback") or {}).get("stable_vote")=="OCCUPIED"
        conflict=any(p and p["center_vote"]=="EMPTY" for p in probes.values())
        shared=a.get("shared_neighbor_anchors",[])
        nested[key]={"shared_guarded_hardware":shared,
                     "association_groups":a["groups"],
                     "annulus_by_source":{mode:((probe["readings"][0].get("features") or {}).get("nested_annulus"))
                                           for mode,probe in probes.items() if probe},
                     "physical_layer_ownership":"unverified",
                     "closed_contours_at_candidate": len(geom["observed_contours"]) if geom else 0}
        baseline=frozen[key]["variants"]["E_fusion"]
        preserved=prior_absence[key]["D_combined"]["status"]
        modes={MODES[0]:{"status":baseline,"reason":frozen[key]["reason"]}}
        for mode,shape,refs in ((MODES[1],None,[]),(MODES[2],geom,[]),(MODES[3],None,feat["verified_distinct_references"]),
                                (MODES[4],geom,feat["verified_distinct_references"])):
            identity=compatibility(shape,refs,occupied,shared)
            status,reason=decide(preserved,a["state"],bool(geom and geom["visibility_candidate"]),
                                 occupied,identity,conflict)
            modes[mode]={"status":status,"reason":reason,"compatibility":identity}
        decisions[key]={"cad_name":row["name"],"family":row["family"],"source":source,
                        "stable_occupancy":(probes.get("associated_fallback") or {}).get("stable_vote","UNCERTAIN"),
                        "visible_family_supported":bool(geom and geom["family_geometry_supported"]),
                        "shared_site":shared,"variants":modes}
    for name,data in (("geometry_compatibility",geometry),("feature_evidence",features),
                      ("nested_hardware_analysis",nested),("experimental_decisions",decisions)):
        write_json(OUT/f"{name}.json",data)
    result=evaluate(decisions)
    result.update(runtime_seconds=perf_counter()-started,peak_working_set_bytes=peak_working_set())
    write_json(OUT/"decision_evaluation.json",result)


if __name__=="__main__":
    main()
