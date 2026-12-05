"""Partial rim geometry on native photo crops. Cues do not establish part identity."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .features import grayscale


@dataclass(frozen=True)
class Rim:
    center_xy: tuple[float, float]
    radii_xy: tuple[float, float]
    angle_degrees: float
    edge_coverage: float
    longest_run_fraction: float
    validity: float
    radial_consistency: float
    radial_step: float
    center_minus_context: float
    interior_texture: float
    inner_edge_coverage: float
    coverage_sectors: tuple[bool, ...]
    profile: tuple[float | None, ...]
    score: float
    scale_ratio: float
    radial_signed_consensus: float


def evaluate_rim(gray, valid, distance, center, radii, angle, anchor, diameter, radius_limit):
    """Sample the same elliptical rays for internal, boundary and external evidence."""
    x,y = center
    a,b = radii
    if min(a,b) < 5 or min(a,b)/max(a,b) < .47:
        return None
    if math.dist(center,anchor) > radius_limit or not .45 <= 2*math.sqrt(a*b)/diameter <= 1.35:
        return None
    theta = np.arange(48)*2*np.pi/48
    phi = np.deg2rad(angle)
    ux = a*np.cos(theta)*np.cos(phi)-b*np.sin(theta)*np.sin(phi)
    uy = a*np.cos(theta)*np.sin(phi)+b*np.sin(theta)*np.cos(phi)
    radial = np.array([.28,.45,.65,.82,.92,1,1.08,1.19,1.36])
    xx = np.rint(x+radial[:,None]*ux).astype(int)
    yy = np.rint(y+radial[:,None]*uy).astype(int)
    h,w = gray.shape
    in_bounds = ((xx>=0)&(yy>=0)&(xx<w)&(yy<h)).all(axis=0)
    xx,yy = xx[:,in_bounds],yy[:,in_bounds]
    valid_rays = valid[yy,xx].all(axis=0)
    okay = np.flatnonzero(in_bounds)[valid_rays]
    fraction = len(okay)/len(theta)
    if fraction < .85:
        return None
    xx,yy = xx[:,valid_rays],yy[:,valid_rays]
    intensities = gray[yy,xx].astype(float)
    # Distance alone rewards tangential crossings. Require a local gradient along a ray.
    local_steps = np.diff(intensities[3:8],axis=0)
    indices = np.argmax(np.abs(local_steps),axis=0)
    signed = local_steps[indices,np.arange(len(okay))]
    edge = (distance[yy[5],xx[5]] <= 2.2)&(np.abs(signed)>=5)
    ring = np.zeros(len(theta),dtype=bool)
    ring[okay] = edge
    if edge.sum() < 10:
        return None
    run = max((len(s) for s in "".join("1" if b else "0" for b in np.tile(ring,2)).split("0")),default=0)
    continuity = min(1.,run/len(theta))
    sectors = tuple(bool(np.any(p)) for p in ring.reshape(8,6))
    signed = signed[edge]
    positive = float(np.mean(signed>0))
    direction = float(np.median(signed))
    profile = tuple(float(np.median(row)) for row in intensities)
    center_delta = float(np.median(intensities[:2])-np.median(intensities[-1]))
    texture = float(np.percentile(intensities[:3],75)-np.percentile(intensities[:3],25))
    inner = float(np.mean(np.min(distance[yy[1:4],xx[1:4]],axis=0)<=1.5))
    coverage = float(ring.mean())
    size = 2*math.sqrt(a*b)/diameter
    score = (.54*coverage + .19*continuity + .16*max(positive,1-positive)
             + .11*max(0.,1-math.dist(center,anchor)/max(1.,radius_limit)))
    return Rim(center,radii,angle,coverage,continuity,fraction,max(positive,1-positive),direction,
               center_delta,texture,inner,sectors,profile,score,size,2*positive-1)


def partial_rims(image, valid, edges, anchor, diameter, radius_limit):
    """Propose arcs by Hough circles and unconstrained ellipse fits to open traces."""
    if diameter < 12 or not edges.any():
        return ()
    gray = grayscale(image)
    distance = cv2.distanceTransform((~edges).astype(np.uint8),cv2.DIST_L2,3)
    reach = math.ceil(radius_limit+.94*diameter)
    x,y = map(round,anchor)
    left,top = max(0,x-reach),max(0,y-reach)
    right,bottom = min(gray.shape[1],x+reach+1),min(gray.shape[0],y+reach+1)
    native = gray[top:bottom,left:right].copy()
    subvalid = valid[top:bottom,left:right]
    if not subvalid.any():
        return ()
    native[~subvalid] = np.median(native[subvalid])
    smooth = cv2.GaussianBlur(native,(5,5),1.2)
    circles = cv2.HoughCircles(smooth,cv2.HOUGH_GRADIENT,1.2,max(6,diameter*.18),
                              param1=85,param2=16,minRadius=max(5,int(diameter*.22)),
                              maxRadius=max(6,int(diameter*.68)))
    proposed = []
    if circles is not None:
        proposed += [((float(cx+left),float(cy+top)),(float(r),float(r)),0.) for cx,cy,r in circles[0][:40]]
    traces,_ = cv2.findContours(edges[top:bottom,left:right].astype(np.uint8),
                                cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    for trace in sorted(traces,key=len,reverse=True)[:60]:
        if len(trace) < max(6,.33*diameter):
            continue
        (cx,cy),(a,b),angle = cv2.fitEllipse(trace)
        values = (cx,cy,a,b,angle)
        if all(math.isfinite(v) for v in values) and max(a,b) <= 1.8*diameter:
            proposed.append(((float(cx+left),float(cy+top)),(a/2,b/2),float(angle)))
    results=[]
    for center,radii,angle in proposed:
        item=evaluate_rim(gray,valid,distance,center,radii,angle,anchor,diameter,radius_limit)
        if item is not None:
            results.append(item)
    distinct=[]
    for item in sorted(results,key=lambda r:-r.score):
        if all(math.dist(item.center_xy,old.center_xy)>5 or abs(item.scale_ratio-old.scale_ratio)>.14 for old in distinct):
            distinct.append(item)
        if len(distinct)==8:
            break
    return tuple(distinct)
