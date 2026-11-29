"""Metric, prior-guided line fitting for raster-derived building boundaries.

No reference labels are used. Simplification identifies arcs only; fitted lines
use all original arc segments, weighted by their length rather than vertex count.
"""
import numpy as np
from shapely.geometry import MultiPolygon, Polygon


def _parts(g):
    return [g] if g.geom_type == 'Polygon' else list(g.geoms)


def _topology(g):
    return sorted(len(p.interiors) for p in _parts(g))


def _axis(reference, tolerance):
    edges = []
    for p in _parts(reference.simplify(tolerance, preserve_topology=True)):
        edges.extend(np.diff(np.asarray(p.exterior.coords), axis=0))
    edges = np.asarray(edges);lengths = np.linalg.norm(edges, axis=1)
    moment = np.sum(lengths * np.exp(4j * np.arctan2(edges[:, 1], edges[:, 0])))
    if lengths.sum() <= 1e-9 or abs(moment) / lengths.sum() < .5:
        return None
    return np.angle(moment) / 4


def _fit(arc, axis, angle_tolerance, tolerance):
    segment = np.diff(arc, axis=0);weights = np.linalg.norm(segment, axis=1)
    samples = (arc[:-1] + arc[1:]) / 2
    valid = weights > 1e-9;samples = samples[valid];weights = weights[valid]
    if not len(samples):raise ValueError('Empty boundary arc')
    centre = np.average(samples, axis=0, weights=weights)
    # Integrate segment covariance: long raster edges must not behave as single
    # point observations when their midpoints happen to coincide.
    residual = samples - centre;v = segment[valid]
    cov = np.einsum('i,ij,ik->jk', weights, residual, residual)
    cov += np.einsum('i,ij,ik->jk', weights / 12, v, v)
    _, vectors = np.linalg.eigh(cov);direction = vectors[:, -1]
    if np.dot(direction, arc[-1] - arc[0]) < 0:direction = -direction
    if axis is not None:
        angle = np.arctan2(direction[1], direction[0])
        delta = (angle - axis + np.pi / 4) % (np.pi / 2) - np.pi / 4
        if abs(delta) <= angle_tolerance:
            aligned = np.array([np.cos(angle - delta), np.sin(angle - delta)])
            normal = np.array([-aligned[1], aligned[0]])
            # Do not force a genuine oblique wall onto a nominal building axis.
            if np.max(np.abs((arc - centre) @ normal)) <= tolerance:
                direction = aligned
    return centre, direction


def _ring(raw, anchors, axis, angle_tolerance, tolerance, max_shift):
    raw = np.asarray(raw, dtype=float)[:-1];anchors = np.asarray(anchors, dtype=float)[:-1]
    origin = raw[0].copy();raw = raw - origin;anchors = anchors - origin
    indices = [int(np.argmin(np.sum((raw - a)**2, axis=1))) for a in anchors]
    if len(set(indices)) != len(indices):raise ValueError('Collapsed anchor correspondence')
    arcs = []
    for i, start in enumerate(indices):
        end = indices[(i+1) % len(indices)]
        ids = np.arange(start, end + 1 if end > start else end + len(raw) + 1) % len(raw)
        arcs.append(raw[ids])
    # Co-oriented adjacent arcs are one wall, not two parallel lines to intersect.
    while len(arcs) > 3:
        lines = [_fit(a, axis, angle_tolerance, tolerance) for a in arcs]
        merge = None
        for i in range(len(arcs)):
            j = (i+1) % len(arcs);a,b = lines[i][1],lines[j][1]
            if np.dot(a,b) < np.cos(np.deg2rad(5)):continue
            joint = np.vstack((arcs[i],arcs[j][1:]))
            centre,direction = _fit(joint,axis,angle_tolerance,tolerance)
            normal = np.array([-direction[1],direction[0]])
            if np.max(np.abs((joint-centre) @ normal)) <= tolerance:
                merge = i;break
        if merge is None:break
        j = (merge+1) % len(arcs);joint = np.vstack((arcs[merge],arcs[j][1:]))
        if j == 0:arcs = [joint] + arcs[1:merge]
        else:arcs = arcs[:merge]+[joint]+arcs[j+1:]
    lines = [_fit(a,axis,angle_tolerance,tolerance) for a in arcs];vertices=[]
    for i,(centre,direction) in enumerate(lines):
        previous,prior_direction = lines[i-1]
        matrix = np.column_stack((prior_direction,-direction))
        if abs(np.linalg.det(matrix)) < np.sin(np.deg2rad(5)):
            raise ValueError('Unstable line intersection')
        point = previous + np.linalg.solve(matrix,centre-previous)[0]*prior_direction
        if np.linalg.norm(point-arcs[i][0]) > max_shift:
            raise ValueError('Corner displacement exceeds bound')
        vertices.append(point+origin)
    return np.vstack((vertices,vertices[0]))


def fit_boundary_lines(geometry, reference, *, tolerance_m, angle_tolerance_deg,
                       max_vertex_shift_m, max_area_change):
    """Return a bounded line-fit proposal, or the untouched input on failure."""
    if geometry.is_empty or not geometry.is_valid or geometry.area <= 0:
        return geometry,'linefit_invalid_input'
    try:
        axis = _axis(reference,tolerance_m)
        tolerance = min(2*tolerance_m,max_vertex_shift_m)
        parts=[]
        for raw in _parts(geometry):
            simple=raw.simplify(tolerance,preserve_topology=True)
            if len(simple.interiors)!=len(raw.interiors):raise ValueError('Hole count changed')
            args=(axis,np.deg2rad(angle_tolerance_deg),tolerance,max_vertex_shift_m)
            shell=_ring(raw.exterior.coords,simple.exterior.coords,*args)
            holes=[_ring(a.coords,b.coords,*args) for a,b in zip(raw.interiors,simple.interiors)]
            parts.append(Polygon(shell,holes))
        result=parts[0] if len(parts)==1 else MultiPolygon(parts)
        if not result.is_valid or result.is_empty or _topology(result)!=_topology(geometry):
            return geometry,'linefit_rejected_topology'
        if abs(result.area-geometry.area)/geometry.area > max_area_change:
            return geometry,'linefit_rejected_area'
        if result.boundary.hausdorff_distance(geometry.boundary) > max_vertex_shift_m+1e-9:
            return geometry,'linefit_rejected_displacement'
        return result,'linefit_applied'
    except (ValueError,np.linalg.LinAlgError):
        return geometry,'linefit_rejected_fit'
