"""Experimental real-image comparison of mounting-site appearance."""
from dataclasses import dataclass
from math import hypot
import re

import cv2
import numpy as np

from .features import grayscale
from .site_structure import describe_site


@dataclass(frozen=True)
class MatchConfig:
    max_scale_ratio: float = 1.55
    max_aspect_ratio: float = 1.5
    max_fill_difference: float = .30
    min_similarity: float = .82
    ambiguity_gap: float = .035
    rotation_bins: int = 3
    min_alpha: float = .85


def name_tokens(name):
    return set(re.findall(r"[a-z]+[0-9]*", name.casefold())) - {"style", "gradeab", "brep", "iso"}


def descriptor(photo, valid, center, diameter, config=MatchConfig()):
    """Use a native structural probe and a fixed relative-scale polar appearance grid."""
    structural = describe_site(photo, valid, center, diameter)
    gray = grayscale(photo)
    valid = np.asarray(valid, dtype=bool)
    if photo.ndim == 3 and photo.shape[2] == 4:
        valid = valid & (photo[:, :, 3] == 255)
    radius = np.linspace(.06, 1.45, 32, dtype=np.float32)[:, None] * diameter/2
    angles = np.arange(48, dtype=np.float32) * (2*np.pi/48)
    x = (center[0]+radius*np.cos(angles)).astype(np.float32)
    y = (center[1]+radius*np.sin(angles)).astype(np.float32)
    support = cv2.remap(valid.astype(np.float32), x, y, cv2.INTER_LINEAR) >= .999
    result = {"structural": structural, "appearance": None, "sample_valid_fraction": float(support.mean())}
    if support.mean() < config.min_alpha or not support[-8:].any() or not structural["features"]:
        return result
    clean = np.where(valid, gray, np.median(gray[valid])).astype(np.float32)
    patch = cv2.remap(clean, x, y, cv2.INTER_LINEAR)
    patch = (patch-np.median(patch[support])) / max(5., float(np.std(patch[support])))
    gx = cv2.Sobel(clean, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(clean, cv2.CV_32F, 0, 1)
    dx, dy = (cv2.remap(g, x, y, cv2.INTER_LINEAR) for g in (gx, gy))
    orientation = (np.arctan2(dy, dx)-angles) % np.pi
    magnitude = np.hypot(dx, dy)
    hog = np.zeros((4, 9), float)
    bins = np.minimum((orientation*9/np.pi).astype(int), 8)
    for i in range(4):
        rings = slice(i*8, (i+1)*8)
        hist = np.bincount(bins[rings][support[rings]], magnitude[rings][support[rings]], minlength=9)
        hog[i] = hist/max(1., hist.sum())
    result["appearance"] = {"normalized_polar": patch.tolist(), "support": support.tolist(),
                            "relative_orientation_histograms": hog.tolist(),
                            "mean_gradient_magnitude": float(magnitude[support].mean())}
    return result


def similarity(target, reference, config):
    a, b = target["appearance"], reference["appearance"]
    x, y = (np.asarray(row["normalized_polar"]) for row in (a, b))
    av, bv = (np.asarray(row["support"]) for row in (a, b))
    polar = []
    for offset in range(-config.rotation_bins, config.rotation_bins+1):
        both = av & np.roll(bv, offset, axis=1)
        if both.mean() < config.min_alpha:
            continue
        values = x[both], np.roll(y, offset, axis=1)[both]
        norm = np.linalg.norm(values[0])*np.linalg.norm(values[1])
        if norm:
            polar.append((float(np.clip(np.dot(*values)/norm, -1., 1.)), offset))
    if not polar:
        return None
    corr, offset = max(polar, key=lambda row: (row[0], -abs(row[1])))
    ah, bh = (np.asarray(row["relative_orientation_histograms"]) for row in (a, b))
    hog = float(np.sqrt(ah*bh).sum()/len(ah))
    af, bf = (row["structural"]["features"] for row in (target, reference))
    ar, br = (np.asarray(f["radial_medians"], dtype=float) for f in (af, bf))
    valid = np.isfinite(ar) & np.isfinite(br)
    radial = None
    if valid.sum() >= 12:
        ar, br = ar[valid], br[valid]
        radial = float(np.exp(-np.mean(np.abs((ar-ar[-3:].mean())-(br-br[-3:].mean())))/20))
    score = .55*max(0., corr) + .30*hog + .15*(radial if radial is not None else 0.)
    return {"score": score, "polar_correlation": corr, "rotation_degrees": offset*7.5,
            "hog_overlap": hog, "radial_similarity": radial,
            "texture_difference": abs(af["interior_texture_p90"]-bf["interior_texture_p90"]),
            "annular_contrast_difference": abs(af["interior_minus_annulus"]-bf["interior_minus_annulus"])}


def compatible(target, ref, config):
    if target["site_key"] == ref["site_key"]:
        return "same_physical_site"
    if target["family"] != ref["family"]:
        return "different_cad_family"
    if not target["descriptor"]["appearance"] or not ref["descriptor"]["appearance"]:
        return "insufficient_valid_appearance"
    scale = ref["diameter"]/target["diameter"]
    aspect = ref["aspect"]/target["aspect"]
    if not 1/config.max_scale_ratio <= scale <= config.max_scale_ratio:
        return "incompatible_scale"
    if not 1/config.max_aspect_ratio <= aspect <= config.max_aspect_ratio:
        return "incompatible_aspect_ratio"
    if abs(ref["fill"] - target["fill"]) > config.max_fill_difference:
        return "incompatible_stencil_fill"
    if target["photo_id"] == ref["photo_id"] and hypot(
            target["center"][0]-ref["center"][0], target["center"][1]-ref["center"][1]) < .35*min(target["diameter"], ref["diameter"]):
        return "overlapping_same_photo_site"
    return None


def recognize(target, references, config=MatchConfig()):
    """References must have been independently screened by the calling mode."""
    structural = target["descriptor"]["structural"]
    result = {"occupancy": "UNCERTAIN", "exact_component": None, "reference": None,
              "same_photo": [], "cross_photo": [], "rejected": [], "reason": "insufficient_reference_coverage"}
    for ref in references:
        reason = compatible(target, ref, config)
        if reason:
            result["rejected"].append({"id": ref["id"], "reason": reason})
            continue
        measures = similarity(target["descriptor"], ref["descriptor"], config)
        if measures is None:
            result["rejected"].append({"id": ref["id"], "reason": "insufficient_shared_support"})
            continue
        group = "same_photo" if target["photo_id"] == ref["photo_id"] else "cross_photo"
        tokens = name_tokens(target["name"]) & name_tokens(ref["name"])
        result[group].append({"id": ref["id"], "provenance": ref["provenance"],
                              "shared_name_tokens": sorted(tokens), "scale_ratio": ref["diameter"]/target["diameter"],
                              **measures})
    for group in ("same_photo", "cross_photo"):
        result[group].sort(key=lambda r: (-r["score"], -len(r["shared_name_tokens"]), r["id"]))
    pool = result["same_photo"] or result["cross_photo"]
    if not pool:
        return result
    top, *others = pool
    if others and top["score"]-others[0]["score"] < config.ambiguity_gap:
        return result | {"reason": "ambiguous_reference"}
    result["reference"] = top
    if structural["occupancy"] == "EMPTY":
        if top["score"] < config.min_similarity:
            return result | {"occupancy": "EMPTY", "reason": "independent_opening_evidence"}
        return result | {"reason": "opening_and_reference_conflict"}
    measured = structural.get("features") or {}
    raised = any("raised surface" in cue for cue in structural["occupied_evidence"])
    if top["score"] >= config.min_similarity and (structural["occupancy"] == "OCCUPIED" or (
            raised and measured.get("interior_texture_p90", 0) >= 5)):
        return result | {"occupancy": "OCCUPIED", "reason": "compatible_reference_and_target_structure"}
    return result | {"reason": "insufficient_complementary_occupancy_evidence"}
