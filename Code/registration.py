"""配准共享评分、刚体波束搜索及邻域局部共识（米/度制）"""

import itertools

import numpy as np
from rasterio.errors import RasterioIOError, RPCError, TransformError, WindowError, WindowEvaluationError
from shapely import (
    STRtree,
    contains_xy,
    get_coordinates,
    get_parts,
    line_interpolate_point,
)
from shapely import (
    points as shapely_points,
)
from shapely.affinity import rotate, translate

from .geometry import increased_overlap_pairs, rings
from .raster import sample_points


class UnsupportedRigidCandidate(ValueError):
    """当前建筑在影像或 DSM 上的有效支持不足，无法完成刚体候选评分"""


def _rigid_sort_key(v):
    """确定性刚体排序优先级：分数降序 -> 位移平方和升序 -> 旋转角绝对值升序 -> 坐标顺序"""
    return (-v[0], v[1]**2 + v[2]**2, abs(v[3]), v[1], v[2], v[3])


def sample_boundary(geometry, spacing_m, *, exterior_only=False):
    """沿多边形边界环按近似均匀间距采样坐标点集"""
    ring_geoms = (p.exterior for p in get_parts(geometry)) if exterior_only else rings(geometry)
    pts = []
    for ring in ring_geoms:
        n = max(1, int(np.ceil(ring.length / spacing_m)))
        dists = np.linspace(0, ring.length, n, endpoint=False)
        pts.extend(get_coordinates(line_interpolate_point(ring, dists)))
    return np.asarray(pts, dtype=float).reshape(-1, 2)


def sample_geometry(geometry, *, boundary_spacing_m, interior_spacing_m):
    """采样建筑多边形边界点，并生成不含孔洞的内部规则网格点集"""
    boundary = sample_boundary(geometry, boundary_spacing_m)
    xmin, ymin, xmax, ymax = geometry.bounds
    x, y = np.meshgrid(
        np.arange(xmin + interior_spacing_m / 2, xmax, interior_spacing_m),
        np.arange(ymin + interior_spacing_m / 2, ymax, interior_spacing_m),
    )
    inside = contains_xy(geometry, x, y)
    return boundary, np.column_stack((x[inside], y[inside]))


def energy(gradient_values, heights, *, reference_support, gradient_weight, height_weight, dispersion):
    """
    计算配准能量：梯度均值奖励减高程离散度惩罚；若 DSM 对应点支持不足则返回 -inf。
    dispersion 支持 'std'（标准差基线）或 'variance'（方差）。
    """
    heights = np.asarray(heights, dtype=float)
    support = np.isfinite(heights)
    ref_sup = np.asarray(reference_support, dtype=bool)

    if support.shape != ref_sup.shape:
        raise ValueError("Reference support must retain point correspondence")
    if support.sum() < 4 or not support[ref_sup].all():
        return -np.inf

    grads = np.asarray(gradient_values, dtype=float)
    grads = grads[np.isfinite(grads)]
    if not grads.size:
        return -np.inf

    supp_h = heights[support]
    if dispersion == "std":
        penalty = np.std(supp_h)
    elif dispersion == "variance":
        penalty = np.var(supp_h)
    else:
        raise ValueError("dispersion must be std or variance")

    return float(gradient_weight * grads.mean() - height_weight * penalty)


def transform_points(points, center, dx, dy, angle_deg):
    """点集绕 center 中心逆时针旋转 angle_deg 度，并施加平移向量 (dx, dy)"""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if not len(pts):
        return pts
    rad = np.deg2rad(angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    rot = np.array([[c, s], [-s, c]])
    return (pts - center) @ rot + center + [dx, dy]


def rigid_geometry(geometry, dx, dy, angle_deg, *, origin="centroid"):
    """对多边形几何施加与 transform_points 一致的刚体变换"""
    orig = tuple(origin) if not isinstance(origin, str) else origin
    rotated = rotate(geometry, angle_deg, origin=orig, use_radians=False)
    return translate(rotated, dx, dy)


def ranked_rigid(candidates, score):
    """对刚体候选去重并评分，按确定性规则排序输出有效候选列表"""
    unique = sorted({tuple(round(float(v), 10) for v in c) for c in candidates})
    scored = [(float(score(*c)), *c) for c in unique]
    valid = [v for v in scored if np.isfinite(v[0])]
    return sorted(valid, key=_rigid_sort_key)


def beam_rigid(score, config, *, return_ranked=False):
    """执行粗网格刚体搜索与逐层细化的 3x3x3 波束搜索。

    ``return_ranked`` is intentionally opt-in so the historical callers keep
    receiving one best tuple while diagnostic runs can retain the local score
    landscape and best-vs-second-best margin.
    """
    extent = config.get("rotation_range_deg", 5.0)
    rot_step = config.get("rotation_step_deg", 1.0)
    angles = sorted({0.0, *(a for a in np.arange(-extent, extent + rot_step * 0.5, rot_step) if abs(a) <= extent + 1e-9)})

    candidates = itertools.product(config["coarse_offsets_m"], config["coarse_offsets_m"], angles)
    coarse = ranked_rigid(candidates, score)
    if not coarse:
        raise UnsupportedRigidCandidate("No supported rigid coarse candidate")

    best = list(coarse)
    seeds = [v[1:] for v in coarse[: config["beam_width"]]]

    for level in range(config["levels"]):
        step = config["step_m"] * (config["decay"] ** level)
        a_step = rot_step * (config["decay"] ** level)
        candidates = [
            (x + dx * step, y + dy * step, a + da * a_step)
            for x, y, a in seeds
            for dx, dy, da in itertools.product((-1, 0, 1), repeat=3)
            if abs(a + da * a_step) <= extent + 1e-9
        ]
        ranked = ranked_rigid(candidates, score)
        if not ranked:
            break
        best.extend(ranked)
        seeds = [v[1:] for v in ranked[: config["beam_width"]]]

    selected = min(best, key=_rigid_sort_key)
    if not return_ranked:
        return selected

    # The same candidate can be visited at several beam levels.  Keep the
    # highest-scoring visit for each transform before calculating a margin.
    unique = {}
    for value in best:
        key = tuple(float(v) for v in value[1:])
        previous = unique.get(key)
        if previous is None or _rigid_sort_key(value) < _rigid_sort_key(previous):
            unique[key] = value
    ranked = sorted(unique.values(), key=_rigid_sort_key)
    return selected, ranked


def roof_ring_settings(config):
    """Validate the optional metric-height reward without changing old scores."""
    if config is None:
        return None
    value = config.get('roof_ring_contrast')
    if value is None:
        return None
    required = {'enabled', 'buffer_m', 'quantile', 'erosion_m', 'weight'}
    if not isinstance(value, dict) or set(value) != required or type(value['enabled']) is not bool:
        raise ValueError('roof_ring_contrast requires exactly enabled/buffer_m/quantile/erosion_m/weight')
    numeric = [value[key] for key in ('buffer_m', 'quantile', 'erosion_m', 'weight')]
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in numeric):
        raise ValueError('roof_ring_contrast parameters must be finite numbers')
    if (not np.isfinite(numeric).all() or value['buffer_m'] <= 0
            or not 0 <= value['quantile'] <= 1 or min(value['erosion_m'], value['weight']) < 0):
        raise ValueError('Invalid roof_ring_contrast parameter range')
    if value['enabled'] and config['dispersion'] != 'std':
        raise ValueError('The metre-valued roof-ring reward requires DSM std dispersion')
    return value if value['enabled'] else None


def _roof_ring_objective(geometry, crs, dsm, config, settings):
    """Move fixed 1m roof/ring samples with each pose, then resample the DSM.

    The point template shares the registration interior spacing.  The .9 roof
    quantile is therefore a sampled approximation, rather than the frozen
    roof_z used for RPC projection.  Missing support never becomes a zero bonus.
    """
    def interior_points(shape):
        if shape.is_empty:
            return np.empty((0, 2), dtype=float)
        xmin, ymin, xmax, ymax = shape.bounds
        spacing = config['interior_spacing_m']
        x, y = np.meshgrid(np.arange(xmin + spacing / 2, xmax, spacing),
                           np.arange(ymin + spacing / 2, ymax, spacing))
        inside = contains_xy(shape, x, y)
        return np.column_stack((x[inside], y[inside]))

    roof = interior_points(geometry.buffer(-settings['erosion_m']) if settings['erosion_m'] else geometry)
    ring = interior_points(geometry.buffer(settings['buffer_m']).difference(geometry))
    points = np.vstack((roof, ring))
    centre = np.asarray(geometry.centroid.coords[0])
    radius = float(np.linalg.norm(points - centre, axis=1).max()) if len(points) else 0.
    angle = min(180., abs(float(config.get('rotation_range_deg', 5.))))
    padding = (max(abs(float(value)) for value in config['coarse_offsets_m'])
               + config['step_m'] * sum(config['decay'] ** level for level in range(config['levels']))
               + 2 * radius * np.sin(np.deg2rad(angle) / 2) + 1.)
    from .alignment import cached_height_sampler
    sample = cached_height_sampler(dsm, points, source_crs=crs, padding_m=padding)
    reference = np.isfinite(sample(points))
    minimum = float(config.get('min_dsm_support_ratio', 0.))
    cache = {}

    def details(pose, origin=None):
        origin = centre if origin is None else np.asarray(origin, dtype=float)
        key = (*map(float, pose), *map(float, origin))
        if key in cache:
            return cache[key]
        values = sample(transform_points(points, origin, *pose))
        roof_values, ring_values = values[:len(roof)], values[len(roof):]
        roof_valid, ring_valid = np.isfinite(roof_values), np.isfinite(ring_values)
        roof_ratio = int(roof_valid.sum()) / len(roof) if len(roof) else 0.
        ring_ratio = int(ring_valid.sum()) / len(ring) if len(ring) else 0.
        result = {'roof_ring_contrast_m': np.nan, 'roof_ring_term': np.nan,
                  'roof_sample_count': len(roof), 'ring_sample_count': len(ring),
                  'valid_roof_support_ratio': roof_ratio, 'valid_ring_support_ratio': ring_ratio}
        if (roof_valid.sum() >= 4 and ring_valid.sum() >= 4
                and roof_ratio >= minimum and ring_ratio >= minimum
                and np.isfinite(values)[reference].all()):
            contrast = float(np.quantile(roof_values[roof_valid], settings['quantile'])
                             - np.median(ring_values[ring_valid]))
            result.update(roof_ring_contrast_m=contrast,
                          roof_ring_term=float(settings['weight'] * max(0., contrast)))
        cache[key] = result
        return result

    return details


def scorer(row, crs, dsm, gradient, project, config):
    """为单栋建筑闭包生成刚体候选评分函数并保留可解释的 score 分解"""
    ring_settings = roof_ring_settings(config)
    ring_objective = (_roof_ring_objective(row.geometry, crs, dsm, config, ring_settings)
                      if ring_settings is not None else None)
    boundary, interior = sample_geometry(
        row.geometry,
        boundary_spacing_m=config["boundary_spacing_m"],
        interior_spacing_m=config["interior_spacing_m"],
    )
    center = np.asarray(row.geometry.centroid.coords[0])

    from .alignment import cached_height_sampler  # 避免循环导入
    radius = float(np.linalg.norm(interior - center, axis=1).max()) if len(interior) else 0.0
    angle = min(180.0, abs(float(config.get("rotation_range_deg", 5.0))))
    padding = (
        max(abs(float(v)) for v in config["coarse_offsets_m"])
        + config["step_m"] * sum(config["decay"] ** lvl for lvl in range(config["levels"]))
        + 2 * radius * np.sin(np.deg2rad(angle) / 2) + 1.0
    )
    sample_heights = cached_height_sampler(dsm, interior, source_crs=crs, padding_m=padding)
    support = np.isfinite(sample_heights(interior))
    details_cache = {}
    h_grad, w_grad = gradient.shape

    def details(dx, dy, rot):
        key = (float(dx), float(dy), float(rot))
        if key in details_cache:
            return details_cache[key]
        t_bnd = transform_points(boundary, center, dx, dy, rot)
        t_int = transform_points(interior, center, dx, dy, rot)
        pixels = project(t_bnd, row.roof_z)
        cols, rows = pixels.T
        projected_valid = (
            np.isfinite(pixels).all(axis=1)
            & (cols >= 0) & (cols < w_grad)
            & (rows >= 0) & (rows < h_grad)
        )
        g_vals = gradient[
            np.floor(rows[projected_valid]).astype(int),
            np.floor(cols[projected_valid]).astype(int),
        ]
        finite_grad = np.isfinite(g_vals)
        g_vals = g_vals[finite_grad]
        heights = sample_heights(t_int)
        finite_height = np.isfinite(heights)
        optical_total = int(len(boundary))
        optical_valid = int(finite_grad.sum())
        dsm_total = int(len(heights))
        dsm_valid = int(finite_height.sum())
        base = {
            "score": -np.inf,
            "image_term": np.nan,
            "dsm_term": np.nan,
            "optical_valid_samples": optical_valid,
            "optical_total_samples": optical_total,
            "valid_optical_support_ratio": optical_valid / optical_total if optical_total else 0.0,
            "projected_optical_support_ratio": int(projected_valid.sum()) / optical_total if optical_total else 0.0,
            "valid_dsm_samples": dsm_valid,
            "total_dsm_samples": dsm_total,
            "valid_dsm_support_ratio": dsm_valid / dsm_total if dsm_total else 0.0,
            "reference_dsm_support_ratio": int(support.sum()) / len(support) if len(support) else 0.0,
        }
        ring_details = ring_objective((dx, dy, rot)) if ring_objective is not None else None
        if ring_details is not None:
            base.update(ring_details)
            if not np.isfinite(ring_details['roof_ring_term']):
                details_cache[key] = base
                return base
        if dsm_valid < 4 or not finite_height[support].all() or not g_vals.size:
            details_cache[key] = base
            return base

        if config["dispersion"] == "std":
            penalty = np.std(heights[finite_height])
        elif config["dispersion"] == "variance":
            penalty = np.var(heights[finite_height])
        else:
            raise ValueError("dispersion must be std or variance")
        image_term = float(config["gradient_weight"] * g_vals.mean())
        dsm_term = float(config["height_weight"] * penalty)
        base.update(
            score=float(image_term - dsm_term + ring_details['roof_ring_term']) if ring_details is not None
                  else float(image_term - dsm_term),
            image_term=image_term,
            dsm_term=dsm_term,
        )
        details_cache[key] = base
        return base

    def score(dx, dy, rot):
        return float(details(dx, dy, rot)["score"])

    # Keep the instrumentation discoverable without changing the public
    # return shape used by the existing alignment and consensus callers.
    score.details = details
    score.reference_dsm_support_ratio = int(support.sum()) / len(support) if len(support) else 0.0

    return score, int(support.sum()), len(support)


def component_scorer(buildings, dsm, gradient, project, config, internal_edge_distance_m):
    """计算建筑群在共享刚体变换下的配准能量评分函数（屏蔽内部共享邻边）"""
    ring_settings = roof_ring_settings(config)
    ring_objectives = ([_roof_ring_objective(geometry, buildings.crs, dsm, config, ring_settings)
                        for geometry in buildings.geometry] if ring_settings is not None else None)
    centres = np.asarray([g.centroid.coords[0] for g in buildings.geometry])
    origin = centres.mean(axis=0)

    boundaries = [sample_boundary(g, config["boundary_spacing_m"], exterior_only=True) for g in buildings.geometry]
    owners = np.concatenate([np.full(len(pts), idx, dtype=np.int64) for idx, pts in enumerate(boundaries)])
    boundary = np.vstack(boundaries)
    total_boundary = len(boundary)

    internal = np.zeros(total_boundary, dtype=bool)
    if total_boundary:
        pairs = STRtree(buildings.geometry.to_numpy()).query(
            shapely_points(boundary), predicate="dwithin", distance=max(0.0, internal_edge_distance_m)
        )
        pt_ids, b_ids = pairs
        internal[pt_ids[owners[pt_ids] != b_ids]] = True

    exposed = ~internal
    boundary = boundary[exposed]
    bnd_heights = buildings.roof_z.to_numpy(dtype=float)[owners[exposed]]

    interiors, supports = [], []
    for g in buildings.geometry:
        _, interior = sample_geometry(
            g, boundary_spacing_m=config["boundary_spacing_m"],
            interior_spacing_m=config["interior_spacing_m"]
        )
        sup = np.isfinite(sample_points(dsm, interior, source_crs=buildings.crs))
        if int(sup.sum()) >= 4:
            interiors.append(interior)
            supports.append(sup)

    disp_fn = np.std if config["dispersion"] == "std" else np.var
    h_grad, w_grad = gradient.shape

    def score(shared, shared_origin=origin):
        if not len(boundary) or not interiors:
            return -np.inf
        t_bnd = transform_points(boundary, shared_origin, *shared)
        pixels = project(t_bnd, bnd_heights)
        cols, rows = pixels.T
        valid = (
            np.isfinite(pixels).all(axis=1)
            & (cols >= 0) & (cols < w_grad)
            & (rows >= 0) & (rows < h_grad)
        )
        g_vals = gradient[np.floor(rows[valid]).astype(int), np.floor(cols[valid]).astype(int)]
        g_vals = g_vals[np.isfinite(g_vals)]
        if not len(g_vals):
            return -np.inf

        penalties = []
        for interior, sup in zip(interiors, supports):
            t_int = transform_points(interior, shared_origin, *shared)
            heights = sample_points(dsm, t_int, source_crs=buildings.crs)
            finite = np.isfinite(heights)
            if not finite[sup].all():
                return -np.inf
            penalties.append(disp_fn(heights[finite]))

        base = float(config["gradient_weight"] * g_vals.mean() - config["height_weight"] * np.median(penalties))
        if ring_objectives is not None:
            rewards = [objective(shared, shared_origin)['roof_ring_term'] for objective in ring_objectives]
            if not rewards or not np.isfinite(rewards).all():
                return -np.inf
            return float(base + np.median(rewards))
        return base

    return score, int(exposed.sum()), total_boundary


def edge_components(geometries, distance_m, min_shared_edge_m=0.0):
    """利用 STRtree 构建按邻接边缘距离聚类的连通图分量"""
    geoms = list(geometries)
    if not geoms:
        return []
    tree = STRtree(geoms)
    parent = list(range(len(geoms)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, g in enumerate(geoms):
        for j in tree.query(g.buffer(distance_m)):
            j = int(j)
            if j <= i or g.distance(geoms[j]) > distance_m:
                continue
            if min_shared_edge_m:
                other = geoms[j]
                nearby = min(
                    g.boundary.buffer(distance_m).intersection(other.boundary).length,
                    other.boundary.buffer(distance_m).intersection(g.boundary).length,
                )
                if nearby < min_shared_edge_m:
                    continue
            ra, rb = root(i), root(j)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

    groups = {}
    for i in range(len(geoms)):
        groups.setdefault(root(i), []).append(i)
    return [groups[k] for k in sorted(groups)]


def fit_ground_plane(xy, elevations, *, threshold_m, trials, min_samples, seed):
    """利用确定性 RANSAC 拟合地面平面 z = ax + by + c，返回预测高程闭包"""
    xy = np.asarray(xy, dtype=float)
    elevations = np.asarray(elevations, dtype=float)
    valid = np.isfinite(xy).all(axis=1) & np.isfinite(elevations)
    xy, elevations = xy[valid], elevations[valid]
    if len(elevations) < max(3, min_samples):
        return None

    origin = xy.mean(axis=0)
    design = np.column_stack((xy - origin, np.ones(len(xy))))
    rng = np.random.default_rng(seed)
    best_inliers, best_error = None, np.inf

    for _ in range(trials):
        idx = rng.choice(len(xy), 3, replace=False)
        coeffs, _, rank, _ = np.linalg.lstsq(design[idx], elevations[idx], rcond=None)
        if rank < 3:
            continue
        residuals = np.abs(design @ coeffs - elevations)
        inliers = residuals <= threshold_m
        count = int(inliers.sum())
        error = float(np.median(residuals[inliers])) if count else np.inf
        if best_inliers is None or count > int(best_inliers.sum()) or (
            count == int(best_inliers.sum()) and error < best_error
        ):
            best_inliers, best_error = inliers, error

    if best_inliers is None or int(best_inliers.sum()) < min_samples:
        return None

    coeffs = np.linalg.lstsq(design[best_inliers], elevations[best_inliers], rcond=None)[0]
    return lambda pts: np.column_stack((np.asarray(pts, dtype=float) - origin, np.ones(len(pts)))) @ coeffs


def approximate_ground(buildings, dsm, params):
    """通过建筑足迹外缓冲采样并拟合 RANSAC 平面模型，估计各建筑中心地面高程"""
    if dsm is None or buildings.empty:
        return None
    spacing = params["ground_sample_spacing_m"]
    limit = params["ground_samples_per_building"]
    obs = []
    for geom in buildings.geometry:
        for line in get_parts(geom.buffer(params["ground_buffer_m"]).boundary):
            count = min(limit, max(4, int(np.ceil(line.length / spacing))))
            dists = (np.arange(count) + 0.5) * line.length / count
            obs.extend(get_coordinates(line_interpolate_point(line, dists)))
    if not obs:
        return None

    xy = np.asarray(obs, dtype=float)
    elevations = sample_points(dsm, xy, source_crs=buildings.crs)
    model = fit_ground_plane(
        xy, elevations, threshold_m=params["ground_ransac_threshold_m"],
        trials=params["ground_ransac_trials"], min_samples=params["min_ground_samples"],
        seed=params["ground_ransac_seed"],
    )
    if model is None:
        return None
    centroids = np.asarray([g.centroid.coords[0] for g in buildings.geometry])
    return model(centroids)


def consensus_transform(values, params, minimum):
    """提取在平移与旋转容差内的内点中位数变换"""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals).all(axis=1)]
    if len(vals) < minimum:
        return None
    med = np.median(vals, axis=0)
    inliers = (
        (np.linalg.norm(vals[:, :2] - med[:2], axis=1) <= params["translation_tolerance_m"])
        & (np.abs(vals[:, 2] - med[2]) <= params["rotation_tolerance_deg"])
    )
    return np.median(vals[inliers], axis=0) if int(inliers.sum()) >= minimum else None


def _rotation_correction(centres, origin, angles_deg):
    """计算旋转中心转移至公共 origin 引起的平移修正向量"""
    offsets = np.asarray(centres, dtype=float) - np.asarray(origin, dtype=float)
    rads = np.deg2rad(np.asarray(angles_deg, dtype=float))
    cos_a, sin_a = np.cos(rads), np.sin(rads)
    rotated = np.column_stack((
        cos_a * offsets[:, 0] - sin_a * offsets[:, 1],
        sin_a * offsets[:, 0] + cos_a * offsets[:, 1],
    ))
    return rotated - offsets


def _to_shared_origin(local_transforms, centres, origin):
    shared = np.asarray(local_transforms, dtype=float).copy()
    shared[:, :2] -= _rotation_correction(centres, origin, shared[:, 2])
    return shared


def _from_shared_origin(shared_transform, centres, origin):
    local = np.repeat(np.asarray(shared_transform, dtype=float)[None, :], len(centres), axis=0)
    local[:, :2] += _rotation_correction(centres, origin, local[:, 2])
    return local


def local_consensus(original, result, dsm, gradient, project, config, *, diagnostics=None):
    """边缘相邻建筑共享稳健刚体变换，以配准能量门禁防止性能退化并消除重叠冲突"""
    native_safety = bool(config.get("native_safety", {}).get("enabled", False))
    sensor_errors = (RasterioIOError, RPCError, TransformError, WindowError,
                     WindowEvaluationError, UnsupportedRigidCandidate, FloatingPointError)
    # These are the last valid independent decisions, not geometries rebuilt
    # from transforms.  A guard fallback must preserve their exact WKB.
    independent_geometries = result.geometry.copy()
    consensus_records = {}
    params = {
        "edge_distance_m": 2, "min_shared_edge_m": 0, "overlap_tolerance_m2": 0.25,
        "low_rise_height_m": 15, "ground_buffer_m": 5, "ground_sample_spacing_m": 5,
        "ground_samples_per_building": 24, "ground_ransac_threshold_m": 2,
        "ground_ransac_trials": 200, "ground_ransac_seed": 0, "min_ground_samples": 12,
        "min_anchor_count": 3, "translation_tolerance_m": 2, "rotation_tolerance_deg": 2,
        "max_relative_energy_loss": 0.02,
        "max_individual_relative_energy_loss": 0.02,
    } | config.get("consensus_parameters", {})

    transform_cols = ["translation_x_m", "translation_y_m", "rotation_deg"]
    # Every independent search can lack sensor support. Missing transforms
    # remain NaN (not an invented identity transform), as in mixed batches.
    for column in transform_cols:
        if column not in result:
            result[column] = np.nan
    transforms = result[transform_cols].to_numpy(dtype=float, copy=True)
    finite_transforms = np.isfinite(transforms).all(axis=1)
    frozen_source = (original['source'].astype(str).ne('OSM').to_numpy()
                     if config.get('geometry_update_existing_only', False)
                     else np.zeros(len(original), dtype=bool))
    # Static native additions remain in the neighbor graph/overlap geometry,
    # but do not act as searched anchors or receive a consensus transform.
    finite_transforms &= ~frozen_source
    components = edge_components(original.geometry, params["edge_distance_m"], params["min_shared_edge_m"])
    try:
        ground = approximate_ground(original, dsm, params)
    except sensor_errors:
        if not native_safety:
            raise
        # Ground fitting only selects anchors. Missing sensor support must not
        # prevent retaining the independent geometry of any object.
        ground = None
    relative_height = (original["roof_z"].to_numpy(dtype=float) - ground) if ground is not None else np.full(len(original), np.nan)

    anchors = finite_transforms.copy() if ground is None else (
        finite_transforms & np.isfinite(relative_height)
        & (relative_height >= -params["ground_ransac_threshold_m"])
        & (relative_height <= params["low_rise_height_m"])
    )
    centres = np.asarray([g.centroid.coords[0] for g in original.geometry])
    scene_origin = centres.mean(axis=0)
    global_transform = consensus_transform(
        _to_shared_origin(transforms[anchors], centres[anchors], scene_origin),
        params, params["min_anchor_count"]
    )

    result["estimated_ground_z"] = ground if ground is not None else np.nan
    result["estimated_height_m"] = relative_height
    result["consensus_ground_model"] = ground is not None
    result["consensus_anchor"] = anchors
    result["consensus_score_delta"] = np.nan

    score_funcs, score_cache = {}, {}
    detail_cache = {}

    def _score(pos, tf):
        key = tuple(float(v) for v in tf)
        try:
            if pos not in score_funcs:
                score_funcs[pos] = scorer(original.iloc[pos], original.crs, dsm, gradient, project, config)[0]
                score_cache[pos] = {}
            if key not in score_cache[pos]:
                score_cache[pos][key] = score_funcs[pos](*key)
            return score_cache[pos][key]
        except sensor_errors:
            if not native_safety:
                raise
            return -np.inf

    def _details(pos, tf):
        key = (pos, *map(float, tf))
        if key not in detail_cache:
            try:
                _score(pos, tf)
                objective = score_funcs.get(pos)
                detail_cache[key] = objective.details(*tf) if objective is not None else {}
            except sensor_errors:
                detail_cache[key] = {}
        return detail_cache[key]

    def _native_guard(pos, proposal):
        """Compare the same object's transforms with the same support sampler."""
        if not finite_transforms[pos] or not np.isfinite(proposal).all():
            return "independent_transform_unavailable", np.nan, np.nan
        before = _details(pos, transforms[pos])
        after = _details(pos, proposal)
        fields = ("score", "image_term", "dsm_term", "valid_optical_support_ratio", "valid_dsm_support_ratio")
        if any(not np.isfinite(record.get(field, np.nan)) for record in (before, after) for field in fields):
            return "individual_evidence_unavailable", before.get("score", np.nan), after.get("score", np.nan)
        if after["score"] < before["score"]:
            return "individual_score_decreased", before["score"], after["score"]
        for field in ("valid_optical_support_ratio", "valid_dsm_support_ratio"):
            if after[field] < before[field]:
                return "individual_support_decreased", before["score"], after["score"]
        if roof_ring_settings(config) is not None:
            for field in ('valid_roof_support_ratio', 'valid_ring_support_ratio'):
                if (not np.isfinite(before.get(field, np.nan)) or not np.isfinite(after.get(field, np.nan))
                        or after[field] < before[field]
                        or after[field] < float(config.get('min_dsm_support_ratio', 0.))):
                    return 'individual_roof_ring_support_unavailable', before['score'], after['score']
        for field, setting in (("valid_optical_support_ratio", "min_optical_support_ratio"),
                               ("valid_dsm_support_ratio", "min_dsm_support_ratio")):
            if after[field] < float(config.get(setting, 0.0)):
                return "individual_support_insufficient", before["score"], after["score"]
        return "accepted", before["score"], after["score"]

    def _eval_individual(comp, shared, orig, source):
        local = _from_shared_origin(shared, centres[comp], orig)
        eligible = [p for p in comp if finite_transforms[p]]
        if not eligible:
            return {"source": source, "local": local, "score": -np.inf, "gain": -np.inf, "admissible": False, "deltas": {}}
        lookup = {p: off for off, p in enumerate(comp)}
        after = np.asarray([_score(p, local[lookup[p]]) for p in eligible])
        before = np.asarray([_score(p, transforms[p]) for p in eligible])
        base = np.asarray([_score(p, (0, 0, 0)) for p in eligible])
        finite = np.isfinite(after) & np.isfinite(before) & np.isfinite(base)
        if not finite.any():
            return {"source": source, "local": local, "score": -np.inf, "gain": -np.inf, "admissible": False, "deltas": {}}
        after_med, before_med, base_med = np.median(after[finite]), np.median(before[finite]), np.median(base[finite])
        admissible = (
            after_med >= base_med
            and after_med >= before_med - params["max_relative_energy_loss"] * max(1.0, abs(before_med))
        )
        return {
            "source": source, "local": local, "score": float(after_med),
            "gain": float(np.median(after[finite] - base[finite])), "admissible": admissible,
            "deltas": {p: float(a - b) for p, a, b in zip(eligible, after, before)},
        }

    def _eval_component(comp, shared, orig, source, group_score, base):
        local = _from_shared_origin(shared, centres[comp], orig)
        try:
            val = group_score(shared, orig)
        except sensor_errors:
            if not native_safety:
                raise
            val = -np.inf
        admissible = np.isfinite(val) and np.isfinite(base) and val >= base
        gain = val - base if admissible else -np.inf
        return {
            "source": source, "local": local, "score": val, "gain": gain,
            "admissible": admissible, "deltas": {p: gain for p in comp},
        }

    component_positions = np.empty(len(original), dtype=np.int64)
    component_gains = {}

    for comp_id, values in enumerate(components):
        comp = np.asarray(values, dtype=np.int64)
        component_positions[comp] = comp_id
        eligible = [p for p in comp if finite_transforms[p]]
        idx_sub = original.index[comp]
        result.loc[idx_sub, "consensus_component"] = comp_id
        result.loc[idx_sub, "consensus_component_size"] = len(comp)
        chosen = None

        if len(comp) > 1 and eligible:
            orig = centres[comp].mean(axis=0)
            try:
                grp_score, _, _ = component_scorer(
                    original.iloc[comp[~frozen_source[comp]]], dsm, gradient, project, config, params["edge_distance_m"]
                )
                base = grp_score(np.zeros(3), orig)
            except sensor_errors:
                if not native_safety:
                    raise
                grp_score = lambda shared, origin: -np.inf
                base = -np.inf
            options = []
            comp_anchors = [p for p in comp if anchors[p]]
            if comp_anchors:
                shared = consensus_transform(
                    _to_shared_origin(transforms[comp_anchors], centres[comp_anchors], orig),
                    params, 1
                )
                if shared is not None:
                    options.append(_eval_component(comp, shared, orig, "component_anchors", grp_score, base))
            if global_transform is not None:
                options.append(_eval_component(comp, global_transform, scene_origin, "global_anchors", grp_score, base))
            options.append(_eval_component(comp, np.zeros(3), orig, "zero_energy_fallback", grp_score, base))

            admissible = [opt for opt in options if opt["admissible"]]
            chosen = max(admissible, key=lambda opt: (opt["score"], opt["source"] == "zero_energy_fallback"),
                         default=options[-1])

        elif eligible and anchors[eligible[0]]:
            p = eligible[0]
            chosen = {
                "source": "independent_anchor", "local": transforms[p][None, :],
                "score": _score(p, transforms[p]), "gain": _score(p, transforms[p]) - _score(p, (0, 0, 0)),
                "admissible": True, "deltas": {p: 0.0},
            }
        elif eligible and global_transform is not None:
            opts = [
                _eval_individual(comp, global_transform, scene_origin, "global_anchors"),
                _eval_individual(comp, np.zeros(3), centres[comp][0], "zero_energy_fallback"),
            ]
            chosen = opts[0] if opts[0]["admissible"] else opts[-1]

        if native_safety and chosen is not None and not chosen["admissible"]:
            chosen = None
        if chosen is None:
            result.loc[idx_sub, "consensus_source"] = "none"
            result.loc[idx_sub, "consensus_status"] = "guarded_individual_fallback" if native_safety else "invalid_transform"
            if native_safety:
                result.loc[idx_sub, "consensus_guard_reason"] = "component_evidence_unavailable"
                if diagnostics is not None:
                    for pos in comp:
                        record = {"building_id": original.iloc[pos].building_id,
                                  "stage": "consensus", "reason": "decision",
                                  "consensus_source": "none", "consensus_status": "guarded_individual_fallback",
                                  "consensus_guard_reason": "component_evidence_unavailable",
                                  "independent_geometry_wkb": independent_geometries.iloc[pos].wkb_hex,
                                  "consensus_geometry_wkb": independent_geometries.iloc[pos].wkb_hex}
                        diagnostics.append(record)
                        consensus_records[pos] = record
            component_gains[comp_id] = -np.inf
            continue

        status = (
            "independent_anchor" if chosen["source"] == "independent_anchor"
            else "fallback_zero_energy" if chosen["source"] == "zero_energy_fallback"
            else "accepted"
        )
        local_transforms = np.asarray(chosen["local"], dtype=float).copy()
        local_status = [status] * len(comp)
        local_source = [chosen["source"]] * len(comp)
        local_deltas = {p: chosen["deltas"].get(p, np.nan) for p in comp}
        individual_scores = {}
        proposed_scores = {}

        # A group-level improvement can still damage one building.  In the
        # adaptive mode, keep the shared transform only when its individual
        # objective is no worse than the independent decision by the permitted
        # relative loss; otherwise retain that building's independent result.
        adaptive = bool(config.get("adaptive_consensus_enabled", False)) and len(comp) > 1
        if adaptive:
            allowed_relative_loss = float(params["max_individual_relative_energy_loss"])
            for off, pos in enumerate(comp):
                if not finite_transforms[pos]:
                    continue
                individual = transforms[pos]
                independent_score = _score(pos, individual)
                proposed_score = _score(pos, local_transforms[off])
                individual_scores[pos] = independent_score
                proposed_scores[pos] = proposed_score
                allowed_loss = allowed_relative_loss * max(1.0, abs(independent_score))
                if (
                    not np.isfinite(proposed_score)
                    or not np.isfinite(independent_score)
                    or proposed_score < independent_score - allowed_loss
                ):
                    local_transforms[off] = individual
                    local_status[off] = "adaptive_individual_fallback"
                    local_source[off] = "independent_fallback"
                else:
                    local_status[off] = "adaptive_consensus_accepted"
                local_deltas[pos] = float(proposed_score - independent_score) if (
                    np.isfinite(proposed_score) and np.isfinite(independent_score)
                ) else np.nan

        result.loc[idx_sub, "consensus_source"] = chosen["source"]
        result.loc[idx_sub, "consensus_status"] = status
        if adaptive:
            component_gain_values = [
                _score(pos, local_transforms[off]) - _score(pos, (0, 0, 0))
                for off, pos in enumerate(comp) if finite_transforms[pos]
            ]
            finite_component_gains = [value for value in component_gain_values if np.isfinite(value)]
            component_gains[comp_id] = (
                float(np.median(finite_component_gains)) if finite_component_gains else chosen["gain"]
            )
        else:
            # Preserve the historical group-level overlap tie-break when the
            # optional adaptive mode is disabled.
            component_gains[comp_id] = chosen["gain"]

        for off, pos in enumerate(comp):
            idx = original.index[pos]
            if frozen_source[pos]:
                result.at[idx, "geometry"] = original.iloc[pos].geometry
                result.at[idx, "consensus_source"] = "source_geometry_preserved"
                result.at[idx, "consensus_status"] = "source_geometry_preserved"
                result.loc[idx, transform_cols] = 0.0
                continue
            loc_tf = local_transforms[off]
            guard_reason = "disabled"
            use_independent = False
            if native_safety:
                guard_reason, independent_score, proposed_score = _native_guard(pos, loc_tf)
                individual_scores[pos], proposed_scores[pos] = independent_score, proposed_score
                use_independent = guard_reason != "accepted"
                if use_independent:
                    loc_tf = transforms[pos]
                    local_source[off] = "independent_fallback"
                    local_status[off] = "guarded_individual_fallback"
                else:
                    local_status[off] = "guarded_consensus_accepted"
                local_deltas[pos] = (float(proposed_score - independent_score)
                                     if np.isfinite(proposed_score) and np.isfinite(independent_score) else np.nan)
            result.at[idx, "consensus_source"] = local_source[off]
            result.at[idx, "consensus_status"] = local_status[off]
            result.at[idx, "adaptive_consensus_action"] = (
                "individual_fallback" if local_status[off] == "adaptive_individual_fallback"
                else "shared_transform" if adaptive else "disabled"
            )
            result.at[idx, "consensus_score_delta"] = local_deltas.get(pos, np.nan)
            unchanged = native_safety and np.array_equal(loc_tf, transforms[pos])
            geometry = independent_geometries.iloc[pos] if use_independent or unchanged else rigid_geometry(original.iloc[pos].geometry, *loc_tf)
            if native_safety and (geometry.is_empty or not geometry.is_valid or not np.isfinite(get_coordinates(geometry)).all()):
                geometry = independent_geometries.iloc[pos]
                loc_tf = transforms[pos]
                guard_reason = "invalid_consensus_geometry"
                result.at[idx, "consensus_source"] = "independent_fallback"
                result.at[idx, "consensus_status"] = "guarded_individual_fallback"
            result.at[idx, "geometry"] = geometry
            if native_safety:
                result.at[idx, "consensus_guard_reason"] = guard_reason
            for name, val in zip(transform_cols, loc_tf):
                result.at[idx, name] = val
            if diagnostics is not None:
                record = {
                    "building_id": original.iloc[pos].building_id,
                    "osm_uid": original.iloc[pos].get("osm_uid", np.nan),
                    "candidate_uid": original.iloc[pos].get("candidate_uid", np.nan),
                    "stage": "consensus",
                    "reason": "decision",
                    "consensus_source": result.at[idx, "consensus_source"],
                    "consensus_status": result.at[idx, "consensus_status"],
                    "consensus_guard_reason": guard_reason,
                    "adaptive_consensus_action": (
                        "individual_fallback" if local_status[off] == "adaptive_individual_fallback"
                        else "shared_transform" if adaptive else "disabled"
                    ),
                    "individual_score": individual_scores.get(pos, np.nan),
                    "proposed_score": proposed_scores.get(pos, np.nan),
                    "consensus_score_delta": local_deltas.get(pos, np.nan),
                    "independent_geometry_wkb": independent_geometries.iloc[pos].wkb_hex,
                    "consensus_geometry_wkb": result.at[idx, "geometry"].wkb_hex,
                }
                diagnostics.append(record)
                consensus_records[pos] = record

    # 冲突检测与重叠回退门禁
    ref_geoms = (independent_geometries if native_safety else original.geometry).to_numpy()
    for _ in range(len(components)):
        conflicts = increased_overlap_pairs(ref_geoms, result.geometry.to_numpy(), params["overlap_tolerance_m2"])
        if not conflicts.shape[1]:
            break
        active = {
            cid for cid, comp in enumerate(components)
            if any(not result.geometry.iloc[p].equals(ref_geoms[p]) for p in comp)
        }
        reject = set()
        for left, right in conflicts.T:
            pair = {component_positions[left], component_positions[right]}
            moving = [cid for cid in pair if cid in active]
            if len(moving) == 1:
                reject.add(moving[0])
            elif len(moving) == 2:
                gains = [component_gains.get(cid, -np.inf) for cid in moving]
                best_gain = max(gains)
                reject.update(cid for cid, g in zip(moving, gains) if g < best_gain)
                if gains[0] == gains[1]:
                    reject.update(moving)
        if not reject:
            break
        for cid in reject:
            comp = components[cid]
            idx_sub = original.index[comp]
            result.loc[idx_sub, "geometry"] = independent_geometries.loc[idx_sub] if native_safety else original.loc[idx_sub, "geometry"]
            result.loc[idx_sub, transform_cols] = transforms[comp] if native_safety else 0.0
            result.loc[idx_sub, "consensus_status"] = "rejected_overlap"
            result.loc[idx_sub, "consensus_source"] = "independent_overlap_fallback" if native_safety else "zero_overlap_fallback"
            component_gains[cid] = -np.inf

    if frozen_source.any():
        frozen_indices = original.index[frozen_source]
        result.loc[frozen_indices, "geometry"] = original.loc[frozen_indices, "geometry"]
        result.loc[frozen_indices, transform_cols] = 0.0
        result.loc[frozen_indices, "consensus_source"] = "source_geometry_preserved"
        result.loc[frozen_indices, "consensus_status"] = "source_geometry_preserved"
        if diagnostics is not None:
            diagnostics.extend({"building_id": original.iloc[pos].building_id,
                                "candidate_uid": original.iloc[pos].get("candidate_uid", np.nan),
                                "source": original.iloc[pos].get("source", ""), "stage": "consensus",
                                "reason": "source_geometry_preserved", "consensus_status": "source_geometry_preserved",
                                "consensus_geometry_wkb": original.iloc[pos].geometry.wkb_hex}
                               for pos in np.flatnonzero(frozen_source))
    for pos, record in consensus_records.items():
        idx = original.index[pos]
        record.update(consensus_geometry_wkb=result.at[idx, "geometry"].wkb_hex,
                      consensus_source=result.at[idx, "consensus_source"],
                      consensus_status=result.at[idx, "consensus_status"])
    return result
