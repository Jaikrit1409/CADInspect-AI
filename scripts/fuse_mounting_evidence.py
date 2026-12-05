"""Evaluate mounting-site evidence on the frozen review split."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import math
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadinspect.config import read_json
from cadinspect.evidence_fusion import FusionConfig, compatible_peers, fuse
from cadinspect.image_io import write_artifact
from cadinspect.schemas import InspectionStatus
from cadinspect.structural_matching import StructuralConfig, inspect_structure
from scripts.inspect_structural_components import index_evidence, load_image, overlay, dino_supplement
from scripts.run_dinov2_pilot import peak_working_set


def validate_annotations(data, template):
    if not isinstance(data,dict) or set(data)!=set(template):
        raise ValueError("Annotation schema differs from the frozen review template")
    if data["coordinate_convention"]!=template["coordinate_convention"]:
        raise ValueError("Annotation coordinate convention differs from the frozen review template")
    allowed={s.value for s in InspectionStatus}
    if set(data["allowed_statuses"])!=allowed:
        raise ValueError("Invalid annotation statuses")
    expected={x["component_id"]:set(x) for x in template["entries"]}
    seen={}
    for row in data["entries"]:
        cid=row["component_id"]
        if cid in seen or cid not in expected or set(row)!=expected[cid]:
            raise ValueError(f"Duplicate or unexpected annotation fields or component: {cid}")
        if row["status"] not in allowed:
            raise ValueError(f"Invalid status for {cid}")
        for key,n in (("observed_mounting_site_center_xy",2),("observed_component_bbox_xyxy_exclusive",4)):
            value=row[key]
            if value is not None and (not isinstance(value,list) or len(value)!=n or
                not all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in value)):
                raise ValueError(f"Invalid annotation geometry for {cid}")
        box=row["observed_component_bbox_xyxy_exclusive"]
        if box is not None and (row["status"]!="PRESENT" or box[0]>=box[2] or box[1]>=box[3]):
            raise ValueError(f"Malformed or non-present component box for {cid}")
        for key in ("visible_evidence","reviewer","verification_source","annotation_notes"):
            if not isinstance(row[key],str) or not row[key].strip():
                raise ValueError(f"Missing {key} for {cid}")
        if row["occlusion"] is not None and type(row["occlusion"]) is not bool:
            raise ValueError(f"Invalid occlusion field for {cid}")
        seen[cid]=row
    if set(seen)!=set(expected) or len(expected)!=6 or Counter(x["status"] for x in seen.values())!={
        "PRESENT":2,"ABSENT":2,"UNCERTAIN":2}:
        raise ValueError("Expected the exact six reviewed IDs and the approved label distribution")
    return seen


def evaluation(decisions, labels):
    rows=[]
    for prediction in decisions:
        label=labels[prediction["component_id"]]
        rows.append({"component_id":prediction["component_id"],"expected":label["status"],
                     "predicted":prediction["status"],"rationale":prediction["rationale"],
                     "annotation":label,"decision":prediction})
    definitive=[r for r in rows if r["expected"] in {"PRESENT","ABSENT"}]
    return {"rows":rows,"correct":sum(r["expected"]==r["predicted"] for r in rows),
            "incorrect":sum(r["expected"]!=r["predicted"] for r in rows),
            "definitive_predictions":sum(r["predicted"] in {"PRESENT","ABSENT"} for r in rows),
            "true_positive":sum(r["expected"]==r["predicted"]=="PRESENT" for r in definitive),
            "true_negative":sum(r["expected"]==r["predicted"]=="ABSENT" for r in definitive),
            "false_positive":sum(r["expected"]=="ABSENT" and r["predicted"]=="PRESENT" for r in definitive),
            "false_negative":sum(r["expected"]=="PRESENT" and r["predicted"]=="ABSENT" for r in definitive),
            "abstentions_on_definitive_labels":sum(r["predicted"] not in {"PRESENT","ABSENT"} for r in definitive),
            "localization_ground_truth_used":False}


def diagnostic(item, decision, output):
    img=overlay(item["image"],item["mask"],item["valid"],item["structure"])
    draw=ImageDraw.Draw(img)
    rims=item["structure"].partial_rim_candidates
    if rims:
        rim=rims[0]
        theta=np.linspace(0,2*np.pi,97)
        a,b=rim.radii_xy
        phi=np.deg2rad(rim.angle_degrees)
        xs=rim.center_xy[0]+a*np.cos(theta)*np.cos(phi)-b*np.sin(theta)*np.sin(phi)
        ys=rim.center_xy[1]+a*np.cos(theta)*np.sin(phi)+b*np.sin(theta)*np.cos(phi)
        for k,visible in enumerate(rim.coverage_sectors):
            indices=slice(k*12,k*12+13)
            draw.line(list(zip(xs[indices],ys[indices])),fill="#f4ba6e" if visible else "#7f776d",width=2)
    observed=decision["observed_candidate_xy"]
    if observed is not None:
        x,y=(a-b for a,b in zip(observed,item["origin"]))
        draw.line((x-6,y,x+6,y),fill="#ffffff",width=2)
        draw.line((x,y-6,x,y+6),fill="#ffffff",width=2)
    write_artifact(output/"overlays"/f"{item['component_id']}.png",img)
    profile=Image.new("RGB",(520,165),"#202631")
    d=ImageDraw.Draw(profile)
    d.text((10,7),item["component_id"]+" | radial samples center to outside",fill="white")
    if rims:
        values=rims[0].profile
        xs=[30+54*k for k in range(len(values))]
        d.line([(x,138-v*.40) for x,v in zip(xs,values)],fill="#f4ba6e",width=2)
        for x,v in zip(xs,values):
            d.text((x-7,143),str(round(v)),fill="white")
    else:
        d.text((10,67),"No measurable partial rim",fill="white")
    write_artifact(output/"radial"/f"{item['component_id']}.png",profile)
    return img


def inspect_group(selected, cv_root, review, deep, changes, config, output):
    items=[]
    source={}
    for record in selected:
        cid=record["component_id"]
        photo,stencil=cid.rsplit("--",1)
        if photo not in source:
            source[photo]={r["stencil_value"]:r for r in
                           read_json(cv_root/photo/"component_evidence.json")["components"]}
        cv=source[photo][int(stencil)]
        assets=record["native"]
        img=load_image(review,assets["real_context"])
        valid=load_image(review,assets["valid_alpha"],binary=True).astype(bool)
        if img.shape[2]==4:
            valid &= img[:,:,3]==255
        expected=load_image(review,assets["expected_mask"],binary=True)
        x,y,u,v=record["search_bbox_xyxy_exclusive"]
        a,b,c,d=record["expected_bbox_xyxy_exclusive"]
        mask=np.zeros((v-y,u-x),dtype=bool)
        mask[b-y:d-y,a-x:c-x]=expected
        structure=inspect_structure(record["name"],img,mask,valid,radius=cv["search_radius_px"],config=config)
        items.append({**record,"photo_id":photo,"origin":(x,y),"image":img,"mask":mask,"valid":valid,
                      "structure":structure,"registration":cv["registration"],"classical_cv":cv["match"],
                      "dino":dino_supplement(deep.get(cid),448,3),"real_reference":changes.get(cid)})
    out=[]
    for item in items:
        decision=fuse(item,compatible_peers(item,items))
        diagnostic(item,decision,output)
        out.append({"decision":decision,"structural_evidence":asdict(item["structure"]),
                    "crop_origin_native_xy":item["origin"],"registration":item["registration"],
                    "classical_cv":item["classical_cv"],"dino_supplement":item["dino"],
                    "optional_real_reference":item["real_reference"]})
        print(item["component_id"],decision["status"].value,flush=True)
    return out


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("outputs/step7b/fusion"))
    parser.add_argument("--annotations",type=Path,default=Path("outputs/step7b/manual_review/priority_mounting_site_annotations.json"))
    parser.add_argument("--without-reference",action="store_true")
    parser.add_argument("--without-dino",action="store_true")
    args=parser.parse_args()
    out=args.output.resolve()
    if not out.is_relative_to(Path("outputs/step7b").resolve()):
        parser.error("Use an output directory under outputs/step7b")
    cv2.setNumThreads(4)
    tick=perf_counter()
    review=Path("outputs/step7a/independent_review").resolve()
    cv_root=Path("outputs/inspection_cv")
    package=Path("outputs/step7b/manual_review/priority_mounting_site_review.zip")
    with ZipFile(package) as archive:
        template=json.loads(archive.read("annotation_template.json"))
    # The split comes from the frozen review package. Label contents never enter inspection.
    dev_ids={r["component_id"] for r in template["entries"]}
    labels=validate_annotations(read_json(args.annotations),template)
    rows=read_json(review/"review_index.json")["entries"]
    if len(rows)!=20 or len({r["component_id"] for r in rows})!=20 or not dev_ids <= {r["component_id"] for r in rows}:
        raise ValueError("Review index does not contain the frozen pilot split")
    config=StructuralConfig(**read_json(Path("configs/structural_inspection.json"))["structural"])
    dino_path=Path("outputs/step7a/dinov2/pilot_results.json")
    ref_path=review.parent/"real_reference_evidence.json"
    deep=index_evidence(dino_path if dino_path.is_file() and not args.without_dino else None,"cases")
    changes=index_evidence(ref_path if ref_path.is_file() and not args.without_reference else None,"entries")
    (out/"overlays").mkdir(parents=True,exist_ok=True)
    (out/"radial").mkdir(exist_ok=True)
    dev=inspect_group([r for r in rows if r["component_id"] in dev_ids],cv_root,review,deep,changes,config,out)
    report=evaluation([r["decision"] for r in dev],labels)
    write_artifact(out/"development_evaluation.json",report)
    unlabeled=inspect_group([r for r in rows if r["component_id"] not in dev_ids],cv_root,review,deep,changes,config,out)
    write_artifact(out/"component_evidence.json",{"rows":dev+unlabeled})
    for title,group in (("reviewed_development",dev),("unlabeled",unlabeled)):
        summary=Counter(r["decision"]["status"] for r in group)
        print(title,dict(summary))
    # Reviewed comparison board is evaluation-only and is written after all predictions.
    board=Image.new("RGB",(1050,700),"#202631")
    draw=ImageDraw.Draw(board)
    for i,row in enumerate(report["rows"]):
        x,y=(i%3)*350,(i//3)*350
        draw.text((x+8,y+6),row["component_id"],fill="white")
        draw.text((x+8,y+26),f"Reviewed {row['expected']} | Model {row['predicted']}",fill="white")
        with Image.open(out/"overlays"/f"{row['component_id']}.png") as img:
            img.thumbnail((328,287))
            board.paste(img,(x+(350-img.width)//2,y+46))
    write_artifact(out/"reviewed_mounting_site_comparison.png",board)
    combined={"settings":asdict(FusionConfig()),"development":[r["decision"] for r in dev],
              "unlabeled":[r["decision"] for r in unlabeled],"wall_seconds":perf_counter()-tick,
              "peak_working_set_bytes":peak_working_set()}
    write_artifact(out/"predictions.json",combined)
    print("Total",combined["wall_seconds"],"s | peak",combined["peak_working_set_bytes"],"bytes")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
