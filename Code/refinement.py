"""DSM 空间 ACM：基于偏微分方程水平集（SPF / DRLSE）与主方向正交规则化的建筑轮廓精细化"""

import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.errors import CRSError, NotGeoreferencedWarning, RasterioError, WindowError
from rasterio.features import geometry_mask, shapes
from scipy.ndimage import distance_transform_edt, laplace
from shapely import STRtree
from shapely.errors import GEOSException
from shapely.geometry import MultiPolygon, Polygon, box, shape
from shapely.ops import unary_union

from .geometry import increased_overlap_pairs, metric_crs, polygon_parts, project_geometry
from .raster import polygon_window
from .registration import scorer as registration_scorer
from .contour_lines import fit_boundary_lines

try:
    from ._acm_cpu import evolve_spf
except ImportError:
    evolve_spf = None


@lru_cache(maxsize=16)
def _pixel_indices(shape):
    """缓存并复用同尺寸窗口的局部网格坐标索引"""
    return np.indices(shape)


def double_well_regularizer(phi):
    """计算双势阱距离正则项 div(d_p(|grad phi|) grad phi) (Li et al., 2010, Eq. 16)"""
    py, px = np.gradient(phi)
    s = np.hypot(px, py)
    dp = np.ones_like(s)

    low = (s > 1e-8) & (s <= 1)
    high = s > 1
    dp[low] = np.sin(2 * np.pi * s[low]) / (2 * np.pi * s[low])
    dp[high] = (s[high] - 1) / s[high]

    return np.gradient(dp * px, axis=1) + np.gradient(dp * py, axis=0)


def evolve(phi, gradient, elevation, theta0, *, config):
    """
    在局部像元网格上执行水平集演化，返回最终 phi（phi < 0 为建筑内部）。
    结合高斯平滑边缘停止函数、高程符号压力函数 (SPF)、曲率项与 Finsler 各向异性方向约束。
    """
    blurred = cv2.GaussianBlur(gradient, (config["gaussian_kernel"],) * 2, config["gaussian_sigma"])
    normalized = (blurred - blurred.min()) / (np.ptp(blurred) + 1e-5)

    g = 1 / (1 + config["gradient_scale"] * normalized**2)
    gy, gx = np.gradient(g)

    diff = (elevation.max() + elevation.min()) / 2 - elevation
    spf = np.sign(diff) * (np.abs(diff) / (np.abs(diff).max() + config["spf_epsilon"])) ** config["spf_power"]

    standard = config.get('method', 'spf_orientation') == 'standard_drlse'

    # 优先调用 CPU 加速后端 (Numba / C)
    if not standard and evolve_spf is not None and os.environ.get('BUILDING_ALIGN_ACM_BACKEND', 'numba') == 'numba':
        return evolve_spf(
            phi, g, gx, gy, spf, theta0, config['max_iter'], config['dt'],
            config['mu'], config['lambda_len'], config['finsler_weight'],
            config['epsilon'], config['advection_gain'], config['alpha_spf']
        )

    # NumPy 通用参考实现
    for _ in range(config["max_iter"]):
        if standard:
            # 齐次 Neumann 边界条件
            phi[0, :], phi[-1, :] = phi[1, :], phi[-2, :]
            phi[:, 0], phi[:, -1] = phi[:, 1], phi[:, -2]

        py, px = np.gradient(phi)
        norm = np.sqrt(px**2 + py**2 + 1e-10)
        nx, ny = px / norm, py / norm
        curvature = np.gradient(nx, axis=1) + np.gradient(ny, axis=0)

        eps = config["epsilon"]
        dirac = ((1 + np.cos(np.pi * phi / eps)) / (2 * eps)) * (np.abs(phi) <= eps)

        if standard:
            regularizer = double_well_regularizer(phi)
            edge = dirac * (gx * nx + gy * ny + g * curvature)
            balloon = config.get('drlse_alpha', 1.0) * g * dirac
        else:
            regularizer = laplace(phi) - curvature
            angle = np.arctan2(py, px)
            anisotropy = 1 - config["finsler_weight"] * np.cos(4 * (angle - theta0))
            edge = dirac * (config["advection_gain"] * (gx * nx + gy * ny) + g * anisotropy * curvature)
            balloon = config["alpha_spf"] * g * dirac * spf

        phi = phi + config["dt"] * (config["mu"] * regularizer + config["lambda_len"] * edge + balloon)

        if not np.isfinite(phi).all():
            raise ValueError("ACM diverged numerically")

    return phi


def topology(geometry):
    """提取几何各面部件的孔洞数量列表并排序，用于拓扑门禁检查"""
    return sorted(len(p.interiors) for p in polygon_parts(geometry))


def _regularize_ring(coordinates, main_direction, angle_tolerance, max_shift):
    """将接近正交的边对齐到主方向，并通过相邻边求交重构环顶点"""
    points = np.asarray(coordinates, dtype=float)
    if len(points) > 1 and np.allclose(points[0], points[-1]):
        points = points[:-1]
    if len(points) < 4:
        return np.vstack((points, points[0]))

    edges = np.roll(points, -1, axis=0) - points
    if np.any(np.linalg.norm(edges, axis=1) <= 1e-9):
        return np.vstack((points, points[0]))

    directions = []
    midpoints = (points + np.roll(points, -1, axis=0)) / 2
    for edge in edges:
        angle = np.arctan2(edge[1], edge[0])
        delta = (angle - main_direction + np.pi / 4) % (np.pi / 2) - np.pi / 4
        if abs(delta) <= angle_tolerance:
            angle -= delta
        directions.append(np.array([np.cos(angle), np.sin(angle)]))

    rebuilt = []
    for i, pt in enumerate(points):
        a, b = directions[i - 1], directions[i]
        det = a[0] * b[1] - a[1] * b[0]
        if abs(det) <= 1e-9:
            rebuilt.append(pt)
            continue
        offset = midpoints[i] - midpoints[i - 1]
        scale = (offset[0] * b[1] - offset[1] * b[0]) / det
        inter = midpoints[i - 1] + scale * a
        rebuilt.append(inter if np.linalg.norm(inter - pt) <= max_shift else pt)

    rebuilt = np.asarray(rebuilt)
    return np.vstack((rebuilt, rebuilt[0]))


def regularize_geometry(geometry, *, tolerance_m, angle_tolerance_deg,
                        max_vertex_shift_m, max_area_change):
    """保守地应用 RDP 几何化简与最长边主方向正交吸附"""
    if geometry.is_empty or not geometry.is_valid:
        return geometry, "rejected_invalid"

    angle_tolerance = np.deg2rad(angle_tolerance_deg)
    regularized = []

    for part in polygon_parts(geometry):
        simplified = part.simplify(tolerance_m, preserve_topology=True)
        if simplified.geom_type != "Polygon" or simplified.is_empty:
            return geometry, "rejected_invalid"

        exterior = np.asarray(simplified.exterior.coords)
        edges = np.diff(exterior, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        if not len(lengths) or lengths.max() <= 1e-9:
            return geometry, "rejected_invalid"

        main_direction = np.arctan2(edges[np.argmax(lengths)][1], edges[np.argmax(lengths)][0])
        shell = _regularize_ring(exterior, main_direction, angle_tolerance, max_vertex_shift_m)
        holes = [_regularize_ring(ring.coords, main_direction, angle_tolerance, max_vertex_shift_m)
                 for ring in simplified.interiors]
        regularized.append(Polygon(shell, holes))

    candidate = regularized[0] if len(regularized) == 1 else MultiPolygon(regularized)
    if candidate.is_empty or not candidate.is_valid:
        return geometry, "rejected_invalid"
    if topology(candidate) != topology(geometry):
        return geometry, "rejected_topology"
    if abs(candidate.area - geometry.area) / geometry.area > max_area_change:
        return geometry, "rejected_area_change"
    if candidate.equals_exact(geometry, 1e-9):
        return geometry, "unchanged"

    return candidate, "applied"


def spatial_tiles(buildings, tile_size_m):
    """将建筑按中心点坐标划入确定性的空间正方形网格切片"""
    if buildings.empty:
        return []
    centroids = np.asarray([g.centroid.coords[0] for g in buildings.geometry])
    origin = centroids.min(axis=0)
    keys = np.floor((centroids - origin) / tile_size_m).astype(np.int64)

    groups = {}
    for pos, key in enumerate(map(tuple, keys)):
        groups.setdefault(key, []).append(pos)
    return [buildings.iloc[groups[k]].copy() for k in sorted(groups)]


def boundary_complexity(geometry, tolerance_m):
    """Count corners at a common metric scale, including holes and all parts."""
    simple = geometry.simplify(tolerance_m, preserve_topology=True)
    return sum(len(p.exterior.coords) - 1 + sum(len(r.coords) - 1 for r in p.interiors)
               for p in polygon_parts(simple))


def select_refinement(original, candidate, *, iou_high, iou_low):
    """根据拓扑完整性与原轮廓的 IoU 阈值评估候选轮廓采纳策略"""
    if candidate.is_empty or not candidate.is_valid or candidate.geom_type not in ("Polygon", "MultiPolygon"):
        return original, "invalid_geometry"
    if topology(original) != topology(candidate):
        return original, "topology_changed"

    iou = original.intersection(candidate).area / original.union(candidate).area
    if iou >= iou_high:
        return candidate, "accepted"
    if iou < iou_low:
        return None, "rejected_low_iou"
    return original, "gray_zone"


def reject_neighbor_overlaps(original, result, neighbors, tolerance_m2, *, all_updates=False):
    """检测重叠增加的建筑对并执行级联回退，确保邻接拓扑不恶化"""
    if "refinement_status" not in result:
        return result, 0

    if all_updates:
        previous = original.set_index('building_id').geometry
        accepted = {row.building_id for row in result.itertuples()
                    if row.building_id in previous.index
                    and not row.geometry.equals_exact(previous.loc[row.building_id], 0)}
    else:
        accepted = set(result.loc[result.refinement_status.isin(
            ["accepted", "evidence_accepted", "native_instance_accepted"]), "building_id"])
    if not accepted:
        return result, 0

    reference = neighbors.drop_duplicates("building_id").reset_index(drop=True)
    positions = {bid: pos for pos, bid in enumerate(reference.building_id)}
    candidate = reference.geometry.to_numpy().copy()

    for row in result.loc[result.building_id.isin(accepted)].itertuples():
        if row.building_id in positions:
            candidate[positions[row.building_id]] = row.geometry

    active = {positions[k] for k in accepted if k in positions}
    rejected = set()

    while active:
        conflicts = increased_overlap_pairs(reference.geometry.to_numpy(), candidate, tolerance_m2)
        current = {pos for pair in conflicts.T for pos in pair if pos in active}
        if not current:
            break
        for pos in current:
            candidate[pos] = reference.geometry.iloc[pos]
        active.difference_update(current)
        rejected.update(current)

    if not rejected:
        return result, 0

    rejected_ids = set(reference.building_id.iloc[sorted(rejected)])
    output = result.copy()
    mask = output.building_id.isin(rejected_ids)
    original_geoms = original.set_index("building_id")["geometry"]
    output.loc[mask, "geometry"] = output.loc[mask, "building_id"].map(original_geoms)
    output.loc[mask, "refinement_status"] = "neighbor_overlap"
    return output, int(mask.sum())


def _finish_native_alternative_diagnostics(result, diagnostics):
    """Record the final local/global collision decision for instance proposals."""
    if diagnostics is None:
        return
    indexed = result.set_index('building_id')
    for item in diagnostics:
        if item.get('stage') != 'native_instance_alternative' or item.get('reason') not in {
            'accepted_pending_overlap', 'accepted'
        }:
            continue
        uid = item['building_id']
        retained = uid in indexed.index and indexed.loc[uid].get('refinement_status') == 'native_instance_accepted'
        if retained and str(indexed.loc[uid].get('native_alternative_uid')) == str(item.get('candidate_uid')):
            item['reason'] = 'accepted'
        else:
            item['reason'] = 'neighbor_overlap' if uid in indexed.index and indexed.loc[uid].get(
                'refinement_status') == 'neighbor_overlap' else 'not_final_geometry'
        if uid in indexed.index:
            item['final_geometry_wkb'] = indexed.loc[uid].geometry.wkb_hex


def guard_native_boundaries(frame, dsm, gradient, project_xy, *, eligible_ids, config,
                            registration_config, diagnostics=None):
    """Propose guarded line fits without changing identities or reading truth.

    The caller supplies only native geometries retained in the selected map,
    including verified OSM instance replacements. Geometries are in frame.crs;
    the sensor context belongs to that object's original source/owner tile.
    Merge independently evaluated context groups, then call
    finalize_native_boundary_proposals once on the complete regional map.
    """
    metric_crs(frame.crs)
    if frame.building_id.duplicated().any():
        raise ValueError('Native boundary proposals require unique identities')
    if getattr(dsm, 'closed', False):
        raise ValueError('Native boundary support dataset is closed')
    eligible = set(map(str, eligible_ids))
    if not eligible <= set(frame.building_id.astype(str)):
        raise ValueError('Native boundary eligibility contains an unknown identity')
    result = frame.copy()
    if 'native_regularization_status' not in result:
        result['native_regularization_status'] = pd.Series('not_eligible', index=result.index, dtype=object)
    tolerance = float(config.get('regularization_tolerance_m', .75))
    angle = float(config.get('regularization_angle_tolerance_deg', 20))
    displacement = float(config.get('regularization_max_vertex_shift_m', 2))
    area_limit = float(config.get('regularization_max_area_change', .15))
    iou_limit = float(config['iou_high'])
    optical_min = float(registration_config.get('min_optical_support_ratio', 0.0))
    dsm_min = float(registration_config.get('min_dsm_support_ratio', 0.0))

    def evidence(row, geometry):
        probe = row.copy()
        probe['geometry'] = geometry
        objective, valid, total = registration_scorer(
            probe, frame.crs, dsm, gradient, project_xy, registration_config)
        details = objective.details(0.0, 0.0, 0.0)
        return {'score': float(details.get('score', np.nan)),
                'optical_support_ratio': float(details.get('valid_optical_support_ratio', np.nan)),
                'dsm_support_ratio': float(details.get('valid_dsm_support_ratio', np.nan)),
                'optical_valid_samples': details.get('optical_valid_samples', np.nan),
                'optical_total_samples': details.get('optical_total_samples', np.nan),
                'dsm_valid_samples': details.get('valid_dsm_samples', valid),
                'dsm_total_samples': details.get('total_dsm_samples', total)}

    for index, row in frame.iterrows():
        if str(row.building_id) not in eligible:
            continue
        original = row.geometry
        info = {'building_id': str(row.building_id), 'source': str(row.get('source', '')),
                'candidate_uid': row.get('native_alternative_uid') if str(row.get('source', '')) == 'OSM'
                                 else row.get('candidate_uid', row.building_id),
                'stage': 'native_boundary_regularization', 'reason': 'not_evaluated',
                'before_geometry_wkb': original.wkb_hex, 'proposal_geometry_wkb': original.wkb_hex,
                'final_geometry_wkb': original.wkb_hex,
                'evidence_before_score': np.nan, 'evidence_after_score': np.nan,
                'evidence_gain': np.nan, 'evidence_final_score': np.nan,
                'before_optical_support_ratio': np.nan, 'after_optical_support_ratio': np.nan,
                'before_dsm_support_ratio': np.nan, 'after_dsm_support_ratio': np.nan,
                'final_optical_support_ratio': np.nan, 'final_dsm_support_ratio': np.nan,
                'topology_before': topology(original), 'topology_after': topology(original),
                'proposal_valid': bool(original.is_valid), 'proposal_iou_with_base': 1.0,
                'proposal_area_change': 0.0, 'proposal_boundary_shift_m': 0.0,
                'iou_min': iou_limit, 'area_change_max': area_limit,
                'boundary_shift_max_m': displacement, 'optical_support_min': optical_min,
                'dsm_support_min': dsm_min, 'linefit_tolerance_m': tolerance,
                'linefit_angle_tolerance_deg': angle,
                'final_iou_with_base': 1.0, 'final_area_change': 0.0, 'final_boundary_shift_m': 0.0}
        if diagnostics is not None:
            diagnostics.append(info)
        roof_z = row.get('roof_z', np.nan)
        if pd.isna(roof_z) or not np.isfinite(float(roof_z)):
            info['reason'] = 'missing_roof_height'
            result.at[index, 'native_regularization_status'] = info['reason']
            continue
        try:
            before = evidence(row, original)
            info.update(evidence_before_score=before['score'], evidence_final_score=before['score'],
                        before_optical_support_ratio=before['optical_support_ratio'],
                        before_dsm_support_ratio=before['dsm_support_ratio'],
                        final_optical_support_ratio=before['optical_support_ratio'],
                        final_dsm_support_ratio=before['dsm_support_ratio'])
            for key in ('optical_valid_samples', 'optical_total_samples', 'dsm_valid_samples', 'dsm_total_samples'):
                info['before_' + key] = before[key]
            if (not all(np.isfinite(before[key]) for key in ('score', 'optical_support_ratio', 'dsm_support_ratio'))
                    or before['optical_support_ratio'] < optical_min or before['dsm_support_ratio'] < dsm_min):
                info['reason'] = 'baseline_support_unavailable'
            else:
                candidate, fit_status = fit_boundary_lines(
                    original, original, tolerance_m=tolerance, angle_tolerance_deg=angle,
                    max_vertex_shift_m=displacement, max_area_change=area_limit)
                info.update(linefit_status=fit_status, proposal_geometry_wkb=candidate.wkb_hex,
                            proposal_valid=bool(not candidate.is_empty and candidate.is_valid),
                            topology_after=topology(candidate) if not candidate.is_empty else [])
                if (candidate.is_empty or not candidate.is_valid
                        or candidate.geom_type not in {'Polygon', 'MultiPolygon'}):
                    info['reason'] = 'invalid_proposal'
                elif candidate.equals(original):
                    info['reason'] = fit_status if fit_status != 'linefit_applied' else 'linefit_unchanged'
                else:
                    iou = original.intersection(candidate).area / original.union(candidate).area
                    area_change = abs(candidate.area - original.area) / original.area
                    shift = candidate.boundary.hausdorff_distance(original.boundary)
                    info.update(proposal_iou_with_base=iou, proposal_area_change=area_change,
                                proposal_boundary_shift_m=shift)
                    if topology(candidate) != topology(original):
                        info['reason'] = 'topology_changed'
                    elif iou < iou_limit:
                        info['reason'] = 'low_iou'
                    elif area_change > area_limit:
                        info['reason'] = 'area_change'
                    elif shift > displacement:
                        info['reason'] = 'boundary_displacement'
                    else:
                        after = evidence(row, candidate)
                        gain = after['score'] - before['score']
                        info.update(evidence_after_score=after['score'], evidence_gain=gain,
                                    after_optical_support_ratio=after['optical_support_ratio'],
                                    after_dsm_support_ratio=after['dsm_support_ratio'])
                        for key in ('optical_valid_samples', 'optical_total_samples', 'dsm_valid_samples', 'dsm_total_samples'):
                            info['after_' + key] = after[key]
                        if (not all(np.isfinite(after[key]) for key in ('score', 'optical_support_ratio', 'dsm_support_ratio'))
                                or after['optical_support_ratio'] < max(optical_min, before['optical_support_ratio'])
                                or after['dsm_support_ratio'] < max(dsm_min, before['dsm_support_ratio'])):
                            info['reason'] = 'proposal_support_unavailable'
                        elif (gain <= 0 or gain < float(config.get('refinement_evidence_min_gain', 0.0))
                              or gain < -float(config.get('refinement_evidence_max_loss', 0.0))):
                            info['reason'] = 'evidence_not_improved'
                        else:
                            result.at[index, 'geometry'] = candidate
                            info['reason'] = 'accepted_pending_overlap'
        except CRSError:
            raise
        except (RasterioError, ValueError, RuntimeError, GEOSException) as exc:
            info.update(reason='support_or_linefit_exception', support_exception_type=type(exc).__name__,
                        support_exception_message=str(exc))
        result.at[index, 'native_regularization_status'] = info['reason']
    return result


def finalize_native_boundary_proposals(previous, proposed, *, config, diagnostics=None):
    """Apply one regional cascade after all sensor-context proposals are merged."""
    if (previous.building_id.duplicated().any() or proposed.building_id.duplicated().any()
            or set(previous.building_id) != set(proposed.building_id) or previous.crs != proposed.crs):
        raise ValueError('Native boundary finalization must preserve identities and CRS')
    old = previous.set_index('building_id')
    for row in proposed.itertuples():
        if row.geometry is None or row.geometry.is_empty or not row.geometry.is_valid:
            raise ValueError('Native boundary finalization contains an invalid geometry')
        if (not row.geometry.equals_exact(old.loc[row.building_id].geometry, 0)
                and getattr(row, 'native_regularization_status', '') not in {'accepted_pending_overlap', 'accepted'}):
            raise ValueError('Native boundary finalization contains an unguarded geometry change')
    work = proposed.copy()
    work['refinement_status'] = pd.Series('native_boundary_candidate', index=work.index, dtype=object)
    checked, _ = reject_neighbor_overlaps(previous, work, previous,
        config.get('overlap_tolerance_m2', .25), all_updates=True)
    result = proposed.copy()
    checked = checked.set_index('building_id')
    for index, row in result.iterrows():
        final = checked.loc[row.building_id].geometry
        result.at[index, 'geometry'] = final
        if not final.equals_exact(row.geometry, 0):
            result.at[index, 'native_regularization_status'] = 'neighbor_overlap'
        elif row.get('native_regularization_status') == 'accepted_pending_overlap':
            result.at[index, 'native_regularization_status'] = 'accepted'
    final_by_id = result.set_index('building_id')
    for info in diagnostics or []:
        if info.get('stage') != 'native_boundary_regularization':
            continue
        uid = info['building_id']
        if uid not in final_by_id.index:
            raise ValueError('Native boundary diagnostic identity is absent from final map')
        final = final_by_id.loc[uid].geometry
        original = old.loc[uid].geometry
        if info['reason'] == 'accepted_pending_overlap':
            info['reason'] = 'accepted' if final.wkb_hex == info['proposal_geometry_wkb'] else 'neighbor_overlap'
        accepted = info['reason'] == 'accepted'
        info.update(final_geometry_wkb=final.wkb_hex,
                    evidence_final_score=info['evidence_after_score'] if accepted else info['evidence_before_score'],
                    final_optical_support_ratio=info['after_optical_support_ratio'] if accepted else info['before_optical_support_ratio'],
                    final_dsm_support_ratio=info['after_dsm_support_ratio'] if accepted else info['before_dsm_support_ratio'],
                    final_iou_with_base=original.intersection(final).area / original.union(final).area,
                    final_area_change=abs(final.area - original.area) / original.area,
                    final_boundary_shift_m=final.boundary.hausdorff_distance(original.boundary))
    return result


def refine_buildings(buildings, dsm, gradient, project_xy, *, config,
                     skip_unsupported=False, diagnostics=None, logger=None, project_factory=None,
                     registration_config=None):
    """空间分块瓦片并行执行 ACM 轮廓细化，统一调度线程/进程后端"""
    policy = config.get('native_alternative_geometry_policy', 'legacy_shape_guard')
    if policy not in {'legacy_shape_guard', 'evidence_only_single_prior'}:
        raise ValueError('Unknown native_alternative_geometry_policy')
    workers = min(16, os.cpu_count() or 1, int(config.get("workers", 1)))
    tiles = spatial_tiles(buildings, config.get("tile_size_m", 512))
    backend = config.get('backend', 'auto')
    dsm_path = getattr(dsm, 'name', None)
    metadata = getattr(project_xy, 'rpc_metadata', None)
    process_ready = metadata is not None and os.path.isfile(str(dsm_path))

    use_process = backend == 'process' or (
        backend == 'auto' and process_ready and workers >= 8 and len(buildings) >= 1024
    )

    halo_m = config.get("neighbor_halo_m", 5)
    geom_tree = STRtree(buildings.geometry.to_numpy())

    def tile_neighbors(t):
        search = box(*t.total_bounds).buffer(halo_m)
        return buildings.iloc[np.sort(geom_tree.query(search, predicate="intersects"))].copy()

    prev_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)  # 避免多进程/多线程与 OpenCV 内部线程池互相争抢

    try:
        if workers == 1 or len(tiles) <= 1 or (not use_process and project_factory is None):
            return _refine_buildings(
                buildings, dsm, gradient, project_xy, config=config,
                skip_unsupported=skip_unsupported, diagnostics=diagnostics,
                logger=logger, neighbors=buildings,
                registration_config=registration_config
            )

        if not isinstance(dsm_path, str):
            raise TypeError("Parallel ACM requires a reopenable DSM path")

        def _refine_tile(tile):
            loc_diag = [] if diagnostics is not None else None
            with rasterio.open(dsm_path) as loc_dsm:
                refined = _refine_buildings(
                    tile, loc_dsm, gradient, project_factory(), config=config,
                    skip_unsupported=skip_unsupported, diagnostics=loc_diag,
                    logger=None, neighbors=tile_neighbors(tile),
                    registration_config=registration_config
                )
            return refined, loc_diag

        if logger is not None:
            logger.info("ACM backend=%s workers=%d tiles=%d tile_size_m=%g",
                        'process' if use_process else 'thread', min(workers, len(tiles)),
                        len(tiles), config.get("tile_size_m", 512))

        if use_process:
            from ._refinement_pool import refine_processes
            tasks = ((t, tile_neighbors(t), config, skip_unsupported, diagnostics is not None,
                      registration_config) for t in tiles)
            completed = refine_processes(tasks, len(tiles), dsm_path, gradient,
                                         buildings.crs, metadata, min(workers, len(tiles)))
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(tiles))) as pool:
                completed = list(pool.map(_refine_tile, tiles))

        if diagnostics is not None:
            diagnostics.extend(item for _, group in completed for item in group)

        combined = pd.concat([f for f, _ in completed])
        combined = combined.loc[buildings.index[buildings.index.isin(combined.index)]].copy()
        combined, rejected = reject_neighbor_overlaps(
            buildings, combined, buildings, config.get("overlap_tolerance_m2", 0.25),
            all_updates=bool(config.get('native_safety_enabled', False))
        )
        if logger is not None and rejected:
            logger.info("ACM global overlap gate reverted buildings=%d", rejected)
        _finish_native_alternative_diagnostics(combined, diagnostics)
        return combined

    finally:
        cv2.setNumThreads(prev_threads)


def _refine_buildings(buildings, dsm, gradient, project_xy, *, config,
                      skip_unsupported, diagnostics, logger, neighbors=None,
                      registration_config=None):
    """局部单瓦片/单线程 ACM 算子：逐栋裁剪局部视窗、水平集演化并收集结果"""
    result = buildings.copy()
    to_bldg = Transformer.from_crs(dsm.crs, buildings.crs, always_xy=True)
    total_t0 = time.perf_counter()
    n_total = len(buildings)
    step = max(1, (n_total + 3) // 4)

    drop_indices = []
    updates = {}  # index -> {col: value}

    guarded = bool(config.get("guarded_refinement_enabled", False)) and registration_config is not None
    guarded_existing_only = bool(config.get("guarded_refinement_existing_only", True))
    support_fallback = bool(config.get("existing_support_fallback_enabled", False))
    native_safety = bool(config.get('native_safety_enabled', False))
    evidence_only_alternatives = config.get('native_alternative_geometry_policy', 'legacy_shape_guard') == 'evidence_only_single_prior'

    def _preserve_existing_on_support_failure(row, reason):
        """Preserve a valid registered/consensus OSM geometry on ACM support failure.

        DL completion candidates deliberately do not enter this branch: they do
        not have a trusted prior geometry and retain the existing rejection
        policy unless native safety protects the valid incoming geometry.
        """
        geometry = row.get("geometry")
        if geometry is None or geometry.is_empty or not geometry.is_valid:
            return False
        if native_safety:
            updates[idx] = {'refinement_status': 'preserved_support_unavailable',
                            'regularization_status': 'support_unavailable'}
            info.update(reason=reason, refinement_action='fallback_previous_geometry',
                        rollback_reason=reason, support_failure_policy='preserve_previous_valid_geometry')
            return True
        if not support_fallback or str(row.get("source", "")) != "OSM":
            return False
        registration_status = str(row.get("registration_status", ""))
        consensus_status = str(row.get("consensus_status", ""))
        registered = registration_status in {"searched", "identity_retained", "height_rollback"}
        consensus_ok = consensus_status not in {"rejected_overlap", "invalid_transform"}
        if config.get("layered_osm_fallback_enabled", False):
            # Invalid consensus leaves the independently registered geometry
            # untouched. Lack of ACM support is not evidence for OSM deletion.
            if registered and consensus_status == "invalid_transform":
                consensus_ok = True
            elif not registered or not consensus_ok:
                from shapely import wkb
                original = row.get('_osm_original_wkb')
                if isinstance(original, str) and original:
                    previous = wkb.loads(original, hex=True)
                    if previous.is_valid and not previous.is_empty:
                        updates[idx] = {'geometry': previous,
                                        'refinement_status': 'refinement_skipped_support',
                                        'regularization_status': 'support_original_osm'}
                        info.update(reason=reason, refinement_action='fallback_original_osm',
                                    rollback_reason=reason, support_failure_policy='preserve_original_osm')
                        return True
        if not registered or not consensus_ok:
            return False
        updates[idx] = {
            "refinement_status": "refinement_skipped_support",
            "regularization_status": "support_unavailable",
        }
        info["reason"] = reason
        info["refinement_action"] = "fallback_previous_geometry"
        info["rollback_reason"] = reason
        info["support_failure_policy"] = "preserve_previous_valid_geometry"
        return True

    def _evidence_details(row, geom_dsm):
        """Evaluate a candidate footprint at identity using the registration objective."""
        probe = row.copy()
        probe["geometry"] = project_geometry(geom_dsm, dsm.crs, buildings.crs)
        objective, valid, total = registration_scorer(
            probe, buildings.crs, dsm, gradient, project_xy, registration_config
        )
        details = objective.details(0.0, 0.0, 0.0)
        return details, int(valid), int(total)

    def _evidence_score(row, geom_dsm):
        details, valid, total = _evidence_details(row, geom_dsm)
        return float(details.get('score', np.nan)), valid, total

    for completed, (idx, row) in enumerate(buildings.iterrows(), 1):
        deformation_for_row = bool(config.get("deformation_enabled", True)) and (
            not bool(config.get("deformation_existing_only", False)) or str(row.get("source", "")) == "OSM"
        )
        geom_dsm = project_geometry(row.geometry, buildings.crs, dsm.crs)
        info = {
            "building_id": row.building_id,
            "osm_uid": row.get("osm_uid", np.nan),
            "candidate_uid": row.get("candidate_uid", np.nan),
            "source": row.get("source", ""),
            "stage": "acm",
            "reason": "supported",
            "registered_geometry_wkb": row.geometry.wkb_hex,
            "topology_valid": np.nan,
            "overlap_valid": np.nan,
            "area_change": np.nan,
            "proposal_iou_with_registered": np.nan,
            "refinement_action": "not_decided",
            "rollback_reason": "",
            "deformation_enabled": deformation_for_row,
            "proposal_mode": "contour_deformation" if deformation_for_row else "identity_registered_geometry",
        }
        if diagnostics is not None:
            diagnostics.append(info)

        try:
            win = polygon_window(dsm, geom_dsm, pad_x=config['padding_px'], pad_y=config['padding_px'])
        except WindowError:
            info['reason'] = 'window_outside_dsm'
            if _preserve_existing_on_support_failure(row, info['reason']):
                continue
            if skip_unsupported:
                drop_indices.append(idx)
                continue
            raise

        tf = dsm.window_transform(win)
        a, b, _, d, e, _ = tf[:6]
        if not np.isclose(np.hypot(a, d), np.hypot(b, e)) or not np.isclose(a * b + d * e, 0):
            raise ValueError("ACM requires square orthogonal DSM cells")

        heights = dsm.read(1, window=win, masked=True).astype(float).filled(np.nan)
        if min(heights.shape) < 3 or not np.isfinite(heights).all():
            info['reason'] = 'small_window' if min(heights.shape) < 3 else 'dsm_window_nodata'
            if _preserve_existing_on_support_failure(row, info['reason']):
                continue
            if skip_unsupported:
                drop_indices.append(idx)
                continue
            raise ValueError(f"{row.building_id}: ACM window needs finite DSM support")

        inside = geometry_mask([geom_dsm], heights.shape, tf, invert=True)
        if not inside.any():
            info['reason'] = 'no_initial_mask_pixels'
            if _preserve_existing_on_support_failure(row, info['reason']):
                continue
            if skip_unsupported:
                drop_indices.append(idx)
                continue
            raise ValueError(f"{row.building_id}: no initial ACM raster support")

        # 将局部像元采样点投影到光学影像空间
        yy, xx = _pixel_indices(heights.shape)
        x_dsm, y_dsm = tf * (xx.ravel() + 0.5, yy.ravel() + 0.5)
        x_bldg, y_bldg = to_bldg.transform(x_dsm, y_dsm)
        try:
            pixels = project_xy(np.column_stack((x_bldg, y_bldg)), heights.ravel())
        except (ValueError, RuntimeError, TypeError, IndexError) as exc:
            if not native_safety:
                raise
            info['support_error'] = f'{type(exc).__name__}: {exc}'
            if _preserve_existing_on_support_failure(row, 'rpc_projection_failed'):
                continue
            raise

        col, rr = pixels.T
        valid_px = (
            np.isfinite(pixels).all(axis=1) &
            (col >= 0) & (col < gradient.shape[1]) &
            (rr >= 0) & (rr < gradient.shape[0])
        )
        if not valid_px.all():
            info['reason'] = 'rpc_image_outside'
            if _preserve_existing_on_support_failure(row, info['reason']):
                continue
            if skip_unsupported:
                drop_indices.append(idx)
                continue
            raise ValueError(f"{row.building_id}: ACM image support incomplete")

        local_grad = gradient[np.floor(rr).astype(int), np.floor(col).astype(int)].reshape(heights.shape)
        if not np.isfinite(local_grad).all():
            info['reason'] = 'image_gradient_nodata'
            if _preserve_existing_on_support_failure(row, info['reason']):
                continue
            if skip_unsupported:
                drop_indices.append(idx)
                continue
            raise ValueError("ACM image window contains NoData")

        if deformation_for_row:
            # 计算主方向与符号距离初值
            rect = np.asarray(geom_dsm.minimum_rotated_rectangle.exterior.coords)
            px_r, py_r = ~tf * (rect[:, 0], rect[:, 1])
            edges = np.diff(np.column_stack((px_r, py_r)), axis=0)
            longest = edges[np.argmax(np.linalg.norm(edges, axis=1))]
            theta0 = np.arctan2(longest[1], longest[0])

            phi0 = distance_transform_edt(~inside) - distance_transform_edt(inside)
            try:
                final_mask = evolve(phi0, local_grad, heights, theta0, config=config) < 0
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                if not native_safety:
                    raise
                info['support_error'] = f'{type(exc).__name__}: {exc}'
                if _preserve_existing_on_support_failure(row, 'contour_evolution_failed'):
                    continue
                raise

            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=NotGeoreferencedWarning)
                cand_geoms = [
                    shape(g) for g, v in shapes(
                        final_mask.astype(np.uint8), mask=final_mask, transform=tf, connectivity=4
                    )
                ]
            candidate = unary_union(cand_geoms)

            if config.get("regularization_enabled", True):
                regularized, reg_status = regularize_geometry(
                    candidate,
                    tolerance_m=config.get("regularization_tolerance_m", 0.75),
                    angle_tolerance_deg=config.get("regularization_angle_tolerance_deg", 20),
                    max_vertex_shift_m=config.get("regularization_max_vertex_shift_m", 2),
                    max_area_change=config.get("regularization_max_area_change", 0.15),
                )
            else:
                regularized, reg_status = candidate, "disabled"

            if config.get("regularization_enabled", True) and config.get("regularization_method", "legacy") == "linefit":
                fitted, fit_status = fit_boundary_lines(
                    candidate, geom_dsm,
                    tolerance_m=config.get("regularization_tolerance_m", 0.75),
                    angle_tolerance_deg=config.get("regularization_angle_tolerance_deg", 20),
                    max_vertex_shift_m=config.get("regularization_max_vertex_shift_m", 2),
                    max_area_change=config.get("regularization_max_area_change", 0.15),
                )
                if fit_status == "linefit_applied":
                    _, fit_acceptance = select_refinement(
                        geom_dsm, fitted, iou_high=config["iou_high"], iou_low=config["iou_low"]
                    )
                    # Reconstruction is an optional replacement of the legacy
                    # proposal, not a reason to discard a previously valid update.
                    if fit_acceptance == "accepted":
                        evidence_ok = True
                        if guarded and (not guarded_existing_only or str(row.get("source", "OSM")) == "OSM"):
                            try:
                                before_score, _, _ = _evidence_score(row, geom_dsm)
                                fitted_score, _, _ = _evidence_score(row, fitted)
                                gain = fitted_score - before_score
                                evidence_ok = (
                                    np.isfinite(gain)
                                    and gain >= float(config.get("refinement_evidence_min_gain", 0.0))
                                    and gain >= -float(config.get("refinement_evidence_max_loss", 0.0))
                                )
                            except (ValueError, RuntimeError, TypeError, IndexError):
                                evidence_ok = False
                        if evidence_ok:
                            regularized, reg_status = fitted, fit_status
                        else:
                            reg_status = "linefit_evidence_legacy_fallback"
                    else:
                        reg_status = "linefit_" + fit_acceptance + "_legacy_fallback"
                else:
                    reg_status = fit_status + "_legacy_fallback"

        else:
            # Identity proposal retains all preceding sensor support checks and
            # all following topology/IoU/evidence/neighbor/fallback gates.
            candidate = regularized = geom_dsm
            reg_status = "deformation_disabled"

        chosen, status = select_refinement(
            geom_dsm, regularized, iou_high=config["iou_high"], iou_low=config["iou_low"]
        )

        # Bound unsupported corner proliferation at the same metric scale.
        # This permits articulated priors while rejecting new raster staircases.
        # Experimental only: the pilot did not support enabling this by default.
        if status == "accepted" and config.get("regularization_complexity_guard_enabled", False):
            tolerance = config.get("regularization_tolerance_m", 0.75)
            if boundary_complexity(regularized, tolerance) > 2 * boundary_complexity(geom_dsm, tolerance):
                chosen, status = geom_dsm, "complexity_rollback"

        # Keep the proposal geometry and the geometry/topology checks in the
        # diagnostic record.  These fields are not consumed by the algorithm.
        proposal_iou = (
            regularized.intersection(geom_dsm).area / regularized.union(geom_dsm).area
            if not regularized.is_empty and not geom_dsm.is_empty
            and regularized.union(geom_dsm).area > 0 else np.nan
        )
        proposal_geometry = (
            (project_geometry(regularized, dsm.crs, buildings.crs) if deformation_for_row else row.geometry)
            if not regularized.is_empty else regularized
        )
        info.update({
            "proposal_geometry_wkb": proposal_geometry.wkb_hex if not proposal_geometry.is_empty else "",
            "topology_valid": bool(topology(regularized) == topology(geom_dsm))
            if not regularized.is_empty else False,
            "overlap_valid": True,
            "area_change": abs(regularized.area - geom_dsm.area) / geom_dsm.area
            if geom_dsm.area > 0 and not regularized.is_empty else np.nan,
            "proposal_iou_with_registered": proposal_iou,
        })

        if status == "accepted":
            evidence_status = status
            evidence_before = evidence_after = evidence_gain = np.nan
            source = str(row.get("source", "OSM"))
            evidence_for_row = guarded and (not guarded_existing_only or source == "OSM")
            if evidence_for_row:
                try:
                    evidence_before, before_valid, before_total = _evidence_score(row, geom_dsm)
                    evidence_after, after_valid, after_total = _evidence_score(row, regularized)
                    evidence_gain = evidence_after - evidence_before
                    info.update({
                        "evidence_before_score": evidence_before,
                        "evidence_after_score": evidence_after,
                        "evidence_gain": evidence_gain,
                        "evidence_before_support_ratio": before_valid / before_total if before_total else 0.0,
                        "evidence_after_support_ratio": after_valid / after_total if after_total else 0.0,
                    })
                    min_gain = float(config.get("refinement_evidence_min_gain", 0.0))
                    max_loss = float(config.get("refinement_evidence_max_loss", 0.0))
                    if (
                        not np.isfinite(evidence_before)
                        or not np.isfinite(evidence_after)
                        or evidence_gain < min_gain
                        or evidence_gain < -max_loss
                    ):
                        chosen = geom_dsm
                        evidence_status = "evidence_rollback"
                        info["rollback_reason"] = "evidence_decrease"
                    else:
                        evidence_status = "evidence_accepted"
                except (ValueError, RuntimeError, TypeError, IndexError):
                    chosen = geom_dsm
                    evidence_status = "evidence_unsupported"
                    info["rollback_reason"] = "evidence_support_failure"
                    info.update({
                        "evidence_before_score": evidence_before,
                        "evidence_after_score": evidence_after,
                        "evidence_gain": evidence_gain,
                    })
            status = evidence_status
            info["refinement_action"] = evidence_status
            updates[idx] = {
                "geometry": project_geometry(chosen, dsm.crs, buildings.crs) if deformation_for_row else row.geometry,
                "refinement_status": status,
                "regularization_status": reg_status,
                "refinement_proposal_mode": "contour_deformation" if deformation_for_row else "identity_registered_geometry",
            }
        elif status == "rejected_low_iou":
            source = str(row.get("source", "OSM"))
            preserve = native_safety or bool(config.get("preserve_existing_on_rejection", False)) and (
                not bool(config.get("guarded_refinement_existing_only", True)) or source == "OSM"
            )
            if preserve:
                updates[idx] = {
                    "refinement_status": "rejected_low_iou_preserved",
                    "regularization_status": reg_status,
                }
                info["reason"] = "rejected_low_iou_preserved"
                info["refinement_action"] = "rollback_preserved"
                info["rollback_reason"] = "low_iou"
            else:
                info["refinement_action"] = "drop"
                info["rollback_reason"] = "low_iou"
                drop_indices.append(idx)
                continue
        else:
            info["refinement_action"] = "rollback_preserved"
            info["rollback_reason"] = status
            updates[idx] = {
                "refinement_status": status,
                "regularization_status": reg_status
            }

        # An overlapping SAM3 instance is an absolute ground-coordinate proposal,
        # not a new map identity or a geometry to move by the OSM pose twice.
        # It competes with the retained ACM result using the same scorer and
        # topology/IoU gates; the common neighbor gate below also checks it.
        alternatives = config.get('native_instance_alternatives', {}).get(str(row.building_id), [])
        if native_safety and str(row.get('source', '')) == 'OSM' and alternatives:
            from shapely import wkb
            incumbent = updates.get(idx, {}).get('geometry', row.geometry)
            incumbent_dsm = project_geometry(incumbent, buildings.crs, dsm.crs)
            try:
                if evidence_only_alternatives:
                    before_details, _, _ = _evidence_details(row, geom_dsm)
                    incumbent_details, _, _ = _evidence_details(row, incumbent_dsm)
                    before_score = float(before_details.get('score', np.nan))
                    incumbent_score = float(incumbent_details.get('score', np.nan))
                else:
                    before_score, _, _ = _evidence_score(row, geom_dsm)
                    incumbent_score, _, _ = _evidence_score(row, incumbent_dsm)
            except (ValueError, RuntimeError, TypeError, IndexError, RasterioError):
                before_score = incumbent_score = np.nan
                before_details = incumbent_details = {}
            winner = None
            probes = []
            for alternative in sorted(alternatives, key=lambda value: str(value.get('candidate_uid', ''))):
                probe = {'building_id': row.building_id, 'osm_uid': row.get('osm_uid', row.building_id),
                         'candidate_uid': alternative.get('candidate_uid'), 'source': 'OSM',
                         'stage': 'native_instance_alternative', 'reason': 'not_evaluated',
                         'evidence_before_score': before_score, 'evidence_after_score': np.nan,
                         'proposal_geometry_wkb': alternative.get('geometry_wkb', '')}
                probes.append(probe)
                try:
                    geometry = wkb.loads(alternative['geometry_wkb'], hex=True)
                    if evidence_only_alternatives and (
                            type(alternative.get('prior_overlap_count')) is not int
                            or alternative['prior_overlap_count'] != 1):
                        probe['reason'] = 'not_single_prior_alternative'
                        continue
                    proposal = project_geometry(geometry, buildings.crs, dsm.crs)
                    _, decision = select_refinement(geom_dsm, proposal, iou_high=config['iou_high'],
                                                    iou_low=config['iou_low'])
                    if decision != 'accepted':
                        if (not evidence_only_alternatives
                                or decision not in {'topology_changed', 'rejected_low_iou', 'gray_zone'}
                                or geometry.is_empty or not geometry.is_valid
                                or geometry.geom_type not in {'Polygon', 'MultiPolygon'}):
                            probe['reason'] = decision
                            continue
                    if evidence_only_alternatives:
                        probe.update(geometry_gate_reason=decision, geometry_gate_bypassed=decision != 'accepted')
                    if registration_config is None or not np.isfinite(before_score) or not np.isfinite(incumbent_score):
                        probe['reason'] = 'evidence_support_failure'
                        continue
                    if evidence_only_alternatives:
                        candidate_details, _, _ = _evidence_details(row, proposal)
                        score = float(candidate_details.get('score', np.nan))
                        support_fields = ['valid_optical_support_ratio', 'valid_dsm_support_ratio']
                        if registration_config.get('roof_ring_contrast', {}).get('enabled', False):
                            support_fields += ['valid_roof_support_ratio', 'valid_ring_support_ratio']
                        support_ok = True
                        for field in support_fields:
                            before = before_details.get(field, np.nan)
                            incumbent_support = incumbent_details.get(field, np.nan)
                            after = candidate_details.get(field, np.nan)
                            probe.update({f'before_{field}': before, f'incumbent_{field}': incumbent_support,
                                          f'proposal_{field}': after})
                            minimum = float(registration_config.get('min_optical_support_ratio'
                                            if field == 'valid_optical_support_ratio' else 'min_dsm_support_ratio', 0.))
                            if (not np.isfinite([before, incumbent_support, after]).all()
                                    or after < max(before, incumbent_support, minimum)):
                                support_ok = False
                        if not support_ok:
                            probe['reason'] = 'evidence_support_decreased_or_unavailable'
                            continue
                        for field in ('roof_ring_contrast_m', 'roof_ring_term'):
                            if field in candidate_details:
                                probe[f'proposal_{field}'] = candidate_details[field]
                    else:
                        score, _, _ = _evidence_score(row, proposal)
                    gain = score - before_score
                    probe.update(evidence_after_score=score, evidence_gain=gain)
                    if (not np.isfinite(score) or gain <= 0
                            or gain < float(config.get('refinement_evidence_min_gain', 0.0))
                            or gain < -float(config.get('refinement_evidence_max_loss', 0.0))):
                        probe['reason'] = 'evidence_not_improved'
                        continue
                    if score <= incumbent_score:
                        probe['reason'] = 'not_best_candidate'
                        continue
                    if winner is not None:
                        winner['reason'] = 'not_best_candidate'
                    winner = probe
                    probe['reason'] = 'accepted_pending_overlap'
                    incumbent, incumbent_score = geometry, score
                    if evidence_only_alternatives:
                        incumbent_details = candidate_details
                except (ValueError, RuntimeError, TypeError, IndexError, KeyError, GEOSException, RasterioError) as exc:
                    probe.update(reason='invalid_or_unsupported_alternative',
                                 error=f'{type(exc).__name__}: {exc}')
            if winner is not None:
                updates[idx] = {'geometry': incumbent, 'refinement_status': 'native_instance_accepted',
                                'regularization_status': 'native_instance_alternative',
                                'refinement_proposal_mode': 'native_instance_alternative',
                                'native_alternative_uid': str(winner['candidate_uid'])}
                info.update(refinement_action='native_instance_accepted',
                            proposal_mode='native_instance_alternative',
                            proposal_geometry_wkb=incumbent.wkb_hex)
            if diagnostics is not None:
                diagnostics.extend(probes)

        if logger is not None and (completed % step == 0 or completed == n_total):
            logger.info("ACM progress: %d/%d (%.1fs)", completed, n_total, time.perf_counter() - total_t0)

    # 集中执行一次性 DataFrame 变更与剔除
    if drop_indices:
        result = result.drop(index=drop_indices)

    for idx, field_dict in updates.items():
        if idx in result.index:
            for col, val in field_dict.items():
                result.at[idx, col] = val

    if neighbors is not None:
        result, rejected = reject_neighbor_overlaps(
            buildings, result, neighbors, config.get("overlap_tolerance_m2", 0.25),
            all_updates=native_safety
        )
        if logger is not None and rejected:
            logger.info("ACM overlap gate reverted buildings=%d", rejected)

    _finish_native_alternative_diagnostics(result, diagnostics)
    if native_safety and (len(result) != len(buildings) or set(result.building_id) != set(buildings.building_id)):
        raise RuntimeError('Native safety lost an identity during refinement')

    return result
