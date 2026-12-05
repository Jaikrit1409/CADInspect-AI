"""Geometry-only center hypotheses for connected CAD stencil regions."""
from math import dist, hypot, pi, sqrt

HARDWARE = {"bolt_or_screw", "nut", "washer"}


def midpoint(box):
    return [(box[0]+box[2])/2, (box[1]+box[3])/2]


def gap(a, b):
    return hypot(max(0, a[0]-b[2], b[0]-a[2]), max(0, a[1]-b[3], b[1]-a[3]))


def cluster_center(regions, family):
    area = sum(r["area_px"] for r in regions)
    box = [min(r["bbox_xyxy_exclusive"][0] for r in regions),
           min(r["bbox_xyxy_exclusive"][1] for r in regions),
           max(r["bbox_xyxy_exclusive"][2] for r in regions),
           max(r["bbox_xyxy_exclusive"][3] for r in regions)]
    w, h = box[2]-box[0], box[3]-box[1]
    fill = area/(w*h)
    # A supported annulus may have a center outside stencil pixels.
    annular = family == "washer" and min(w,h)/max(w,h) >= .65 and .15 <= fill <= .8
    center = midpoint(box) if annular else [
        sum(r["centroid_xy"][axis]*r["area_px"] for r in regions)/area for axis in range(2)]
    return {"center": center, "area": area, "box": box, "region_ids": [r["id"] for r in regions],
            "annular_box_proxy": annular}


def analyze(record, family, perimeter):
    ordered = sorted(record["regions"], key=lambda r: -r["area_px"])
    regions = []
    for i, r in enumerate(ordered, 1):
        x,y,u,v = r["bbox_xyxy_exclusive"]
        p = perimeter[i-1]
        regions.append(r | {"id": i, "aspect_ratio": (u-x)/(v-y),
                            "box_fill": r["area_px"]/((u-x)*(v-y)),
                            "perimeter_px": p, "compactness": 4*pi*r["area_px"]/p**2 if p else None})
    if not regions:
        return {"state": "NOT_ASSESSABLE", "regions": [], "strategies": {}, "candidates": []}
    largest = regions[0]
    box = record["bbox_xyxy_exclusive"]
    center = record["centroid_xy"]
    largest_center = largest["centroid_xy"]
    groups = []
    pending = regions.copy()
    while pending:
        seed = pending.pop(0)
        a = seed["bbox_xyxy_exclusive"]
        diameter = sqrt((a[2]-a[0])*(a[3]-a[1]))
        neighbors = [r for r in pending if gap(a, r["bbox_xyxy_exclusive"]) <= .16*diameter
                     and dist(seed["centroid_xy"], r["centroid_xy"]) <= .85*diameter]
        group = [seed, *neighbors]
        groups.append(cluster_center(group, family))
        pending = [r for r in pending if r not in neighbors]
    groups.sort(key=lambda r: -r["area"])
    candidates = [r for r in groups if r["area"] >= .25*groups[0]["area"]]
    dominance = groups[0]["area"]/record["area_px"]
    unique = len(candidates) == 1 and dominance >= .60
    strategies = {"A": midpoint(box), "B": center}
    if family in HARDWARE:
        strategies |= {"C": midpoint(largest["bbox_xyxy_exclusive"]), "D": largest_center,
                       "E": groups[0]["center"], "F": groups[0]["center"] if unique else None}
    return {"state": "VISIBLE", "regions": regions, "region_count": len(regions),
            "largest_fraction": largest["area_px"]/record["area_px"],
            "largest_to_centroid_px": dist(largest_center, center),
            "largest_to_bbox_center_px": dist(largest_center, midpoint(box)),
            "max_centroid_separation_px": max(dist(a["centroid_xy"], b["centroid_xy"])
                 for i,a in enumerate(regions) for b in regions[i:]),
            "distance_to_largest_px": [dist(r["centroid_xy"], largest_center) for r in regions],
            "comparable_regions": sum(r["area_px"] >= .25*largest["area_px"] for r in regions),
            "clusters": groups, "candidates": candidates if family in HARDWARE else [],
            "ambiguous": family in HARDWARE and not unique, "strategies": strategies}
