"""建筑物米制刚体/平移配准：边界梯度奖励减去内部高程离散惩罚，支持多进程/多线程与局部共识"""

import itertools
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
from rasterio.errors import RasterioIOError, RPCError, TransformError, WindowError, WindowEvaluationError
from rasterio.windows import Window
from shapely import get_coordinates

from .raster import sample_points
from .geometry import increased_overlap_pairs, polygon_parts
from .registration import (
    UnsupportedRigidCandidate,
    beam_rigid,
    local_consensus,
    rigid_geometry,
    scorer,
)

try:
    from ._sampling_cpu import candidate_energies, translated_heights
except ImportError:
    candidate_energies = translated_heights = None


def cached_height_sampler(dataset, points, *, source_crs, padding_m):
    """读取局部 DSM 窗口并闭包缓存，加速邻域候选平移点的高程采样"""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if not len(pts):
        return lambda xy: np.full(len(np.asarray(xy).reshape(-1, 2)), np.nan)
    if source_crs != dataset.crs or not dataset.transform.is_rectilinear:
        return lambda xy: sample_points(dataset, xy, source_crs=source_crs)

    tf = dataset.transform
    col, row = ~tf * (pts[:, 0], pts[:, 1])
    pixel_size = min(abs(tf.a), abs(tf.e))
    pad_px = int(np.ceil(padding_m / pixel_size)) + 2

    c0 = max(0, int(np.floor(np.nanmin(col))) - pad_px)
    r0 = max(0, int(np.floor(np.nanmin(row))) - pad_px)
    c1 = min(dataset.width - 1, int(np.ceil(np.nanmax(col))) + pad_px)
    r1 = min(dataset.height - 1, int(np.ceil(np.nanmax(row))) + pad_px)

    if c1 < c0 or r1 < r0:
        return lambda xy: sample_points(dataset, xy, source_crs=source_crs)

    data = dataset.read(1, window=Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1), masked=True).astype(float).filled(np.nan)
    h_win, w_win = data.shape

    def sample(xy):
        xy_arr = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = np.full(len(xy_arr), np.nan)
        finite = np.isfinite(xy_arr).all(axis=1)
        if not finite.any():
            return out

        c, r = ~tf * (xy_arr[finite, 0], xy_arr[finite, 1])
        # 若超出缓存窗口但在栅格内，回退至全局采样
        in_raster = (c >= 0) & (c < dataset.width) & (r >= 0) & (r < dataset.height)
        in_cache = (c >= c0) & (c < c0 + w_win) & (r >= r0) & (r < r0 + h_win)
        if np.any(in_raster & ~in_cache):
            return sample_points(dataset, xy, source_crs=source_crs)

        valid = in_cache & np.isfinite(c) & np.isfinite(r)
        ids = np.flatnonzero(finite)[valid]
        vals = data[np.floor(r[valid]).astype(int) - r0, np.floor(c[valid]).astype(int) - c0]
        out[ids] = np.where(np.isfinite(vals), vals, np.nan)
        return out

    if translated_heights is not None:
        sample.translations = lambda xy, offsets: translated_heights(xy, offsets, data, tuple((~tf)[:6]), c0, r0)

    return sample


def ranked_translations(candidates, score, score_many=None):
    """对平移候选去重并评分排序；相同得分时优先保留位移平方和最小的候选"""
    unique = dict.fromkeys(tuple(map(float, xy)) for xy in candidates)
    if score_many is not None:
        scores = score_many(tuple(unique))
        if len(scores) != len(unique):
            raise ValueError("Batch score count must match candidate count")
    else:
        scores = [score(*xy) for xy in unique]

    valid = [(float(s), dx, dy) for s, (dx, dy) in zip(scores, unique) if np.isfinite(s)]
    return sorted(valid, key=lambda v: (-v[0], v[1]**2 + v[2]**2, v[1], v[2]))


def beam_translation(score, *, initial_xy, step_m, levels, beam_width, decay, score_many=None):
    """纯平移的多层波束搜索，每层保留前 beam_width 个候选并衰减步长"""
    seeds = [tuple(initial_xy)]
    all_ranked = []

    for level in range(levels):
        step = step_m * (decay ** level)
        candidates = [
            (x + ox * step, y + oy * step)
            for x, y in seeds
            for ox, oy in itertools.product((-1, 0, 1), repeat=2)
        ]
        ranked = ranked_translations(candidates, score, score_many=score_many)
        if not ranked:
            raise ValueError("No candidate has sufficient image/DSM support")
        all_ranked.extend(ranked)
        seeds = [v[1:] for v in ranked[:beam_width]]

    return min(all_ranked, key=lambda v: (-v[0], v[1]**2 + v[2]**2, v[1], v[2]))


def _verified_rigid_pose(initial, proposal):
    """Recover a proper rigid pose from corresponding vertices; never alter P."""
    if (initial is None or proposal is None or initial.is_empty or proposal.is_empty
            or not initial.is_valid or not proposal.is_valid
            or initial.geom_type != proposal.geom_type):
        return None, np.nan
    structure = lambda geometry: [(len(part.exterior.coords), tuple(len(ring.coords) for ring in part.interiors))
                                  for part in polygon_parts(geometry)]
    if structure(initial) != structure(proposal):
        return None, np.nan
    before, after = get_coordinates(initial), get_coordinates(proposal)
    if (before.shape != after.shape or len(before) < 3
            or not np.isfinite(before).all() or not np.isfinite(after).all()):
        return None, np.nan
    origin_before, origin_after = before.mean(axis=0), after.mean(axis=0)
    try:
        left, _, right = np.linalg.svd((before - origin_before).T @ (after - origin_after))
    except np.linalg.LinAlgError:
        return None, np.nan
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right
    angle = float(np.rad2deg(np.arctan2(rotation[0, 1], rotation[0, 0])))
    centre = np.asarray(initial.centroid.coords[0])
    displacement = (centre - origin_before) @ rotation + origin_after - centre
    pose = (float(displacement[0]), float(displacement[1]), angle)
    rebuilt = get_coordinates(rigid_geometry(initial, *pose))
    error = float(np.linalg.norm(rebuilt - after, axis=1).max())
    return (pose if error <= 1e-6 else None), error


def recover_registered_proposals(initial, safe, proposals, dsm, gradient, project_xy, *,
                                 config, mode, eligible_ids, parent_diagnostics, diagnostics=None):
    """Recover only collision-reverted OSM proposals without withdrawing safe S.

    This finite development mechanism uses no truth or new rigid search. Every
    collision is compared with immutable B, never with an accumulated tolerance.
    A full proposal keeps its exact saved geometry after rigid verification;
    shortened poses use the same original centroid and the declared decay.
    """
    if mode not in {'restore_object', 'restore_pair', 'restore_partial'}:
        raise ValueError('Unknown preregistered registration recovery mechanism')
    settings = config['alignment']
    if not settings.get('use_consensus', False):
        raise ValueError('Registration recovery requires consensus to remain enabled')
    tolerance = float(config['acm']['overlap_tolerance_m2'])
    if mode == 'restore_partial' and (settings['decay'] != .3 or settings['levels'] != 2):
        raise ValueError('Partial recovery requires the declared parent decay and levels')
    ids = initial.building_id.astype(str)
    if not initial.index.is_unique or ids.duplicated().any():
        raise ValueError('Registration recovery requires unique identities and indices')
    for frame in (safe, proposals):
        if (not frame.index.equals(initial.index) or list(frame.building_id.astype(str)) != list(ids)
                or frame.crs != initial.crs):
            raise ValueError('Registration recovery requires identical ordered identities, indices and CRS')
        for column in ('source', 'owner_tile_id', 'source_tile'):
            if (column in initial) != (column in frame):
                raise ValueError(f'Registration recovery immutable field differs: {column}')
            if column in initial:
                a, b = initial[column], frame[column]
                if not bool(((a.isna() & b.isna()) | a.eq(b).fillna(False)).all()):
                    raise ValueError(f'Registration recovery immutable field differs: {column}')
    if any(geometry is None or geometry.is_empty or not geometry.is_valid for geometry in safe.geometry):
        raise ValueError('The registration recovery starting map must be valid')
    native = initial.source.astype(str).ne('OSM')
    for frame in (safe, proposals):
        if any(a.wkb_hex != b.wkb_hex for a, b in zip(initial.loc[native].geometry, frame.loc[native].geometry)):
            raise ValueError('Registration recovery cannot change native geometries')
    reference = initial.geometry.to_numpy()
    if increased_overlap_pairs(reference, safe.geometry.to_numpy(), tolerance).shape[1]:
        raise ValueError('The registration recovery starting map contains a new conflict')
    eligible = set(map(str, eligible_ids))
    if not eligible <= set(ids):
        raise ValueError('Registration recovery eligibility contains an unknown identity')
    result = safe.copy()
    positions = {uid: position for position, uid in enumerate(ids)}
    labels = dict(zip(ids, initial.index))
    current = result.geometry.to_numpy().copy()
    parent = pd.DataFrame(parent_diagnostics)
    selected = (parent.loc[parent.stage.astype(str).eq('registration') & parent.reason.astype(str).eq('selected')]
                if {'stage', 'reason', 'building_id', 'best_minus_second', 'registration_confidence'} <= set(parent)
                else pd.DataFrame())
    sensor_errors = (RasterioIOError, RPCError, TransformError, WindowError, WindowEvaluationError,
                     UnsupportedRigidCandidate, FloatingPointError)
    records, contexts, full, accepted = [], {}, {}, set()

    def record(uid, fraction=1.0):
        item = {'building_id': uid, 'source': str(initial.at[labels[uid], 'source']),
                'stage': 'registration_recovery', 'mode': mode, 'fraction': fraction,
                'reason': 'not_evaluated', 'accepted': False, 'parent_search_margin': np.nan,
                'parent_registration_confidence': '', 'parent_margin_is_inherited': True,
                'before_score': np.nan, 'proposal_score': np.nan, 'gain': np.nan,
                'before_optical_support_ratio': np.nan, 'proposal_optical_support_ratio': np.nan,
                'before_dsm_support_ratio': np.nan, 'proposal_dsm_support_ratio': np.nan,
                'blocking_ids': [], 'pair_ids': [], 'collision_attempts': 0,
                'initial_geometry_wkb': initial.at[labels[uid], 'geometry'].wkb_hex,
                'safe_geometry_wkb': safe.at[labels[uid], 'geometry'].wkb_hex,
                'proposal_geometry_wkb': None, 'final_geometry_wkb': safe.at[labels[uid], 'geometry'].wkb_hex}
        records.append(item)
        if diagnostics is not None:
            diagnostics.append(item)
        return item

    if gradient is None or np.asarray(gradient).size == 0:
        for uid in sorted(eligible):
            record(uid)['reason'] = 'missing_gradient'
        return result
    if np.asarray(gradient).ndim != 2:
        raise ValueError('Registration recovery requires a two-dimensional gradient')

    def evaluate(uid, fraction, info):
        context = contexts[uid]
        pose = tuple(fraction * value for value in context['pose'])
        geometry = proposals.at[labels[uid], 'geometry'] if fraction == 1.0 else rigid_geometry(
            initial.at[labels[uid], 'geometry'], *pose)
        info.update(parent_search_margin=context['margin'], parent_registration_confidence=context['confidence'],
                    rigid_fit_max_error_m=context['error'], translation_x_m=pose[0], translation_y_m=pose[1],
                    rotation_deg=pose[2], proposal_geometry_wkb=geometry.wkb_hex)
        try:
            before, after = context['before'], context['objective'].details(*pose)
        except sensor_errors as error:
            info.update(reason='sensor_support_failure_preserved', exception_type=type(error).__name__, exception=str(error))
            return None
        fields = ('score', 'image_term', 'dsm_term', 'valid_optical_support_ratio', 'valid_dsm_support_ratio')
        for name, details in (('before', before), ('proposal', after)):
            info[name + '_score'] = details.get('score', np.nan)
            info[name + '_optical_support_ratio'] = details.get('valid_optical_support_ratio', np.nan)
            info[name + '_dsm_support_ratio'] = details.get('valid_dsm_support_ratio', np.nan)
        if any(not np.isfinite(details.get(field, np.nan)) for details in (before, after) for field in fields):
            info['reason'] = 'nonfinite_evidence_preserved'
            return None
        gain = float(after['score'] - before['score'])
        info['gain'] = gain
        if gain <= float(settings.get('tau_update', 0.0)) or gain < float(settings.get('confidence_medium_gain', 0.0)):
            info['reason'] = 'insufficient_score_gain'
            return None
        for field, option in (('valid_optical_support_ratio', 'min_optical_support_ratio'),
                              ('valid_dsm_support_ratio', 'min_dsm_support_ratio')):
            if after[field] < before[field] or after[field] < float(settings.get(option, 0.0)):
                info['reason'] = 'support_decreased_or_insufficient'
                return None
        margin = context['margin']
        if np.isfinite(margin) and margin < float(settings.get('confidence_medium_margin', 0.0)):
            info['reason'] = 'parent_search_ambiguity'
            return None
        high = gain >= float(settings.get('confidence_high_gain', np.inf)) and (
            not np.isfinite(margin) or margin >= float(settings.get('confidence_high_margin', np.inf)))
        info['confidence'] = 'high' if high else 'medium'
        if not high and (np.hypot(*pose[:2]) > float(settings.get('confidence_medium_max_translation_m', np.inf))
                         or abs(pose[2]) > float(settings.get('confidence_medium_max_rotation_deg', np.inf))):
            info['reason'] = 'medium_motion_limit'
            return None
        if geometry.is_empty or not geometry.is_valid or not np.isfinite(get_coordinates(geometry)).all():
            info['reason'] = 'invalid_proposal_preserved'
            return None
        info['reason'] = 'admissible_pending_collision'
        return {'uid': uid, 'fraction': fraction, 'pose': pose, 'geometry': geometry,
                'gain': gain, 'score': float(after['score']), 'details': after, 'record': info}

    for uid in sorted(eligible):
        info = record(uid)
        label = labels[uid]
        before_row, safe_row, proposal_row = initial.loc[label], safe.loc[label], proposals.loc[label]
        if (str(before_row.source) != 'OSM' or safe_row.geometry.wkb_hex != before_row.geometry.wkb_hex
                or proposal_row.geometry.equals(before_row.geometry)):
            info['reason'] = 'not_collision_reverted_osm'
            continue
        pose, error = _verified_rigid_pose(before_row.geometry, proposal_row.geometry)
        info['rigid_fit_max_error_m'] = error
        if pose is None:
            info['reason'] = 'rigid_verification_failed'
            continue
        rows = selected.loc[selected.building_id.astype(str).eq(uid)] if len(selected) else pd.DataFrame()
        if rows.empty:
            info['reason'] = 'parent_registration_decision_unavailable'
            continue
        margins = pd.to_numeric(rows.best_minus_second, errors='coerce').to_numpy(float)
        confidences = rows.registration_confidence.astype(str).to_numpy()
        if (not np.all((margins == margins[0]) | (np.isnan(margins) & np.isnan(margins[0])))
                or len(set(confidences)) != 1 or confidences[0] not in {'low', 'medium', 'high'}):
            info['reason'] = 'parent_registration_decision_ambiguous'
            continue
        if pd.isna(before_row.get('roof_z', np.nan)) or not np.isfinite(before_row.roof_z):
            info['reason'] = 'baseline_roof_unavailable'
            continue
        try:
            objective, _, _ = scorer(before_row, initial.crs, dsm, gradient, project_xy, settings)
            original_details = objective.details(0.0, 0.0, 0.0)
        except sensor_errors as error:
            info.update(reason='sensor_support_failure_preserved', exception_type=type(error).__name__, exception=str(error))
            continue
        contexts[uid] = {'pose': pose, 'error': error, 'margin': float(margins[0]),
                         'confidence': confidences[0], 'objective': objective, 'before': original_details}
        candidate = evaluate(uid, 1.0, info)
        if candidate is not None:
            full[uid] = candidate

    def blockers(candidates):
        replacements = {positions[value['uid']]: value['geometry'] for value in candidates}
        blocked = set()
        for left, geometry in replacements.items():
            for right in range(len(current)):
                if left == right:
                    continue
                neighbour = replacements.get(right, current[right])
                if not geometry.intersects(neighbour):
                    continue
                if geometry.intersection(neighbour).area > reference[left].intersection(reference[right]).area + tolerance:
                    blocked.add(str(ids.iloc[right]))
                    if right in replacements:
                        blocked.add(str(ids.iloc[left]))
        return sorted(blocked)

    def assign(label, column, value):
        if column not in result:
            numeric = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))
            result[column] = pd.Series(np.nan if numeric else None, index=result.index,
                                       dtype=float if numeric else object)
        try:
            result.at[label, column] = value
        except TypeError:
            if column == result.geometry.name:
                raise
            result[column] = result[column].astype(object)
            result.at[label, column] = value

    def accept(candidates, reason):
        pair_ids = sorted(value['uid'] for value in candidates) if len(candidates) == 2 else []
        for candidate in candidates:
            uid, fraction, info = candidate['uid'], candidate['fraction'], candidate['record']
            label = labels[uid]
            if fraction == 1.0:
                for column in result.columns.intersection(proposals.columns):
                    if column != result.geometry.name:
                        assign(label, column, proposals.at[label, column])
            assign(label, result.geometry.name, candidate['geometry'])
            for field, value in zip(('translation_x_m', 'translation_y_m', 'rotation_deg'), candidate['pose']):
                assign(label, field, value)
            for field, value in {'registration_status': 'searched', 'registration_action': reason,
                                 'registration_confidence': info['confidence'],
                                 'identity_score': info['before_score'], 'registration_score': candidate['score'],
                                 'registration_score_gain': candidate['gain'], 'registration_recovery_mode': mode,
                                 'registration_recovery_fraction': fraction,
                                 'registration_recovery_parent_margin': info['parent_search_margin']}.items():
                assign(label, field, value)
            current[positions[uid]] = candidate['geometry']
            accepted.add(uid)
            info.update(reason=reason, pair_ids=pair_ids, blocking_ids=[])

    ordered = sorted(full.values(), key=lambda value: (-value['gain'], value['uid']))

    def object_closure():
        changed = True
        while changed:
            changed = False
            for candidate in ordered:
                if candidate['uid'] in accepted:
                    continue
                blocked = blockers([candidate])
                candidate['record']['collision_attempts'] += 1
                if blocked:
                    candidate['record'].update(reason='blocked_collision', blocking_ids=blocked)
                else:
                    accept([candidate], 'accepted_object')
                    changed = True

    object_closure()
    if mode == 'restore_pair':
        while True:
            remaining = [value for value in ordered if value['uid'] not in accepted]
            blocked_by = {value['uid']: set(blockers([value])) for value in remaining}
            pairs = [(a, b) for a, b in itertools.combinations(remaining, 2)
                     if b['uid'] in blocked_by[a['uid']] or a['uid'] in blocked_by[b['uid']]]
            pairs.sort(key=lambda pair: (-(pair[0]['gain'] + pair[1]['gain']), tuple(sorted(value['uid'] for value in pair))))
            selected_pair = next((pair for pair in pairs if not blockers(pair)), None)
            if selected_pair is None:
                break
            accept(selected_pair, 'accepted_pair')
            object_closure()
    elif mode == 'restore_partial':
        shortened = []
        for uid in sorted(contexts):
            if uid in accepted:
                continue
            for exponent in (1, 2):
                fraction = float(settings['decay'] ** exponent)
                candidate = evaluate(uid, fraction, record(uid, fraction))
                if candidate is not None:
                    shortened.append(candidate)
        shortened.sort(key=lambda value: (-value['gain'], value['uid'], -value['fraction']))
        changed = True
        while changed:
            changed = False
            for candidate in shortened:
                if candidate['uid'] in accepted:
                    continue
                blocked = blockers([candidate])
                candidate['record']['collision_attempts'] += 1
                if blocked:
                    candidate['record'].update(reason='blocked_collision', blocking_ids=blocked)
                else:
                    accept([candidate], 'accepted_partial')
                    changed = True

    if increased_overlap_pairs(reference, result.geometry.to_numpy(), tolerance).shape[1]:
        raise AssertionError('Registration recovery introduced a conflict against immutable B')
    for uid in ids:
        if uid not in accepted and result.at[labels[uid], 'geometry'].wkb_hex != safe.at[labels[uid], 'geometry'].wkb_hex:
            raise AssertionError('Registration recovery changed an unaccepted safe geometry')
    for item in records:
        item['final_geometry_wkb'] = result.at[labels[item['building_id']], 'geometry'].wkb_hex
        item['accepted'] = item['reason'] in {'accepted_object', 'accepted_pair', 'accepted_partial'}
        if item['reason'] == 'admissible_pending_collision':
            item['reason'] = 'another_fraction_selected' if item['building_id'] in accepted else 'not_selected'
    return result


def align_buildings(buildings, dsm, image_gradient, project_xy, *, config,
                    diagnostics=None, project_factory=None, logger=None):
    """
    逐栋执行米制刚体配准（平移+旋转波束搜索），返回几何更新后的 GeoDataFrame 副本。
    支持进程池/线程池分块并发与全局局部共识（local_consensus）优化。
    """
    result = buildings.copy()
    native_safety = bool(config.get('native_safety', {}).get('enabled', False))
    workers = min(os.cpu_count() or 1, max(1, int(config.get('workers', 1))))
    logger = logger or logging.getLogger(__name__)
    sensor_errors = (RasterioIOError, RPCError, TransformError, WindowError, WindowEvaluationError, FloatingPointError)

    def retain_sensor_failure(index, row, error, context, started):
        # A failed sensor evaluation supplies no new rigid decision. Preserve
        # the exact preceding geometry and distinguish unavailable transforms
        # from a measured identity transform. Configuration errors still raise.
        result.at[index, 'registration_status'] = 'sensor_support_failure_preserved'
        result.at[index, 'registration_action'] = 'previous_geometry_retained'
        for field in ('translation_x_m', 'translation_y_m', 'rotation_deg'):
            result.at[index, field] = np.nan
        result.at[index, 'runtime'] = time.perf_counter() - started
        if diagnostics is not None:
            diagnostics.append({'building_id': row.building_id, 'source': row.get('source', ''),
                                'stage': 'registration', 'reason': 'sensor_support_failure_preserved',
                                'evaluation_context': context, 'exception_type': type(error).__name__,
                                'exception': str(error), 'independent_geometry_wkb': row.geometry.wkb_hex})

    # --- 并行分块调度 ---
    if workers > 1 and len(buildings) > 1:
        n_chunks = min(workers * 8, len(buildings))
        splits = np.linspace(0, len(buildings), n_chunks + 1, dtype=int)
        chunks = [buildings.iloc[s:e].copy() for s, e in itertools.pairwise(splits) if e > s]
        local_diag = [[] for _ in chunks] if diagnostics is not None else [None] * len(chunks)

        def _work(args):
            chunk, chunk_diag = args
            local_cfg = dict(config, workers=1, use_consensus=False)
            proj = project_factory() if project_factory is not None else project_xy
            if getattr(dsm, 'name', None) and isinstance(dsm.name, str):
                with rasterio.open(dsm.name) as local_dsm:
                    return align_buildings(chunk, local_dsm, image_gradient, proj,
                                           config=local_cfg, diagnostics=chunk_diag)
            return align_buildings(chunk, dsm, image_gradient, proj, config=local_cfg, diagnostics=chunk_diag)

        backend = config.get('backend', 'auto')
        metadata = getattr(project_xy, 'rpc_metadata', None)
        process_ready = metadata is not None and os.path.isfile(str(getattr(dsm, 'name', '')))
        use_process = (backend == 'process') or (backend == 'auto' and process_ready and len(buildings) >= 128)

        if use_process and not process_ready:
            raise ValueError('Process registration requires a file-backed DSM and RPC metadata')

        logger.info('Registration backend=%s workers=%d buildings=%d chunks=%d',
                    'process' if use_process else 'thread', workers, len(buildings), len(chunks))

        if use_process:
            from ._alignment_pool import register_processes
            parts, reports = register_processes(
                chunks, dsm.name, image_gradient, buildings.crs, metadata,
                dict(config, workers=1, use_consensus=False), workers,
                diagnostics is not None, logger
            )
            local_diag = [reports]
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as pool:
                parts = list(pool.map(_work, zip(chunks, local_diag)))

        if diagnostics is not None:
            diagnostics.extend(item for group in local_diag for item in group)

        combined = pd.concat(parts)
        if config.get('use_consensus', False) and len(combined):
            return local_consensus(buildings, combined, dsm, image_gradient, project_xy, config,
                                   diagnostics=diagnostics)
        return combined

    # --- 单进程逐栋刚体配准 ---
    for index, row in buildings.iterrows():
        t0 = time.perf_counter()
        if config.get('geometry_update_existing_only', False) and str(row.get('source', '')) != 'OSM':
            # The source-scoped route keeps native added geometry static. Its
            # common support, quality and later ACM support gates still run.
            result.at[index, 'registration_status'] = 'identity_retained'
            result.at[index, 'registration_action'] = 'source_geometry_preserved'
            for field in ('translation_x_m', 'translation_y_m', 'rotation_deg'):
                result.at[index, field] = 0.0
            result.at[index, 'runtime'] = time.perf_counter() - t0
            if diagnostics is not None:
                diagnostics.append({'building_id': row.building_id,
                                    'candidate_uid': row.get('candidate_uid', np.nan),
                                    'source': row.get('source', ''), 'stage': 'registration',
                                    'reason': 'source_geometry_preserved',
                                    'registration_action': 'source_geometry_preserved',
                                    'independent_geometry_wkb': row.geometry.wkb_hex})
            continue
        try:
            objective, valid, total = scorer(row, buildings.crs, dsm, image_gradient, project_xy, config)
        except sensor_errors as error:
            if not native_safety:
                raise
            retain_sensor_failure(index, row, error, 'scorer_initialization', t0)
            continue

        if diagnostics is not None:
            diagnostics.append({
                'building_id': row.building_id, 'stage': 'registration',
                'reason': 'support', 'valid_samples': valid, 'total_samples': total
            })

        if valid < 4:
            result.at[index, 'registration_status'] = 'insufficient_dsm_support'
            result.at[index, 'runtime'] = time.perf_counter() - t0
            continue

        try:
            retain_search = diagnostics is not None or config.get('safe_update_enabled', False) or config.get('confidence_enabled', False)
            searched = beam_rigid(objective, config, return_ranked=retain_search)
            if retain_search:
                best, ranked = searched
            else:
                best, ranked = searched, []
        except UnsupportedRigidCandidate:
            result.at[index, 'registration_status'] = 'insufficient_image_support'
            result.at[index, 'runtime'] = time.perf_counter() - t0
            if diagnostics is not None:
                info = {
                    'building_id': row.building_id, 'stage': 'registration',
                    'reason': 'insufficient_image_support', 'valid_samples': 0, 'total_samples': total
                }
                if config.get('roof_ring_contrast', {}).get('enabled', False):
                    try:
                        baseline = objective.details(0., 0., 0.)
                        info.update({f'identity_{field}': baseline.get(field, np.nan)
                                     for field in ('roof_ring_contrast_m', 'roof_ring_term',
                                                   'valid_roof_support_ratio', 'valid_ring_support_ratio',
                                                   'roof_sample_count', 'ring_sample_count')})
                        info['unsupported_support_type'] = ('roof_ring' if not np.isfinite(
                            baseline.get('roof_ring_term', np.nan)) else 'optical_or_interior_dsm')
                    except sensor_errors:
                        info['unsupported_support_type'] = 'roof_ring_baseline_unavailable'
                diagnostics.append(info)
            continue
        except sensor_errors as error:
            if not native_safety:
                raise
            retain_sensor_failure(index, row, error, 'rigid_search', t0)
            continue

        # Retain the complete local decision context for development-only
        # diagnostics.  This is deliberately computed from the same scorer as
        # the search, so the instrumentation cannot introduce a second
        # objective.
        best_score, dx, dy, rot = best
        second_score = ranked[1][0] if len(ranked) > 1 else -np.inf
        try:
            identity_details = objective.details(0.0, 0.0, 0.0)
            best_details = objective.details(dx, dy, rot)
            second_details = objective.details(*ranked[1][1:]) if len(ranked) > 1 else {}
        except sensor_errors as error:
            if not native_safety:
                raise
            retain_sensor_failure(index, row, error, 'selected_support', t0)
            continue
        identity_score = float(identity_details['score'])
        score_gain = float(best_score - identity_score) if np.isfinite(best_score) and np.isfinite(identity_score) else np.nan
        margin = float(best_score - second_score) if np.isfinite(best_score) and np.isfinite(second_score) else np.nan
        source = str(getattr(row, 'source', 'OSM'))

        medium_gain = float(config.get('confidence_medium_gain', config.get('tau_update', 0.0)))
        high_gain = float(config.get('confidence_high_gain', max(medium_gain * 2.0, medium_gain + 1e-6)))
        medium_margin = float(config.get('confidence_medium_margin', 0.0))
        high_margin = float(config.get('confidence_high_margin', max(medium_margin * 2.0, medium_margin + 1e-6)))
        optical_ratio = float(best_details.get('valid_optical_support_ratio', 0.0))
        dsm_ratio = float(best_details.get('valid_dsm_support_ratio', 0.0))
        if not np.isfinite(score_gain) or score_gain < medium_gain or (np.isfinite(margin) and margin < medium_margin):
            confidence = 'low'
        elif score_gain >= high_gain and (not np.isfinite(margin) or margin >= high_margin):
            confidence = 'high'
        else:
            confidence = 'medium'

        use_identity = False
        action = 'apply_best'
        existing_only = bool(config.get('safe_update_existing_only', True))
        safe_for_row = bool(config.get('safe_update_enabled', False)) and (not existing_only or source == 'OSM')
        if safe_for_row:
            use_identity = (
                not np.isfinite(identity_score)
                or not np.isfinite(score_gain)
                or score_gain <= float(config.get('tau_update', 0.0))
                or optical_ratio < float(config.get('min_optical_support_ratio', 0.0))
                or dsm_ratio < float(config.get('min_dsm_support_ratio', 0.0))
            )
            if use_identity:
                action = 'identity_retained'

        if bool(config.get('confidence_enabled', False)) and source == 'OSM':
            if confidence == 'low':
                use_identity = True
                action = 'identity_low_confidence'
            elif confidence == 'medium':
                max_translation = float(config.get('confidence_medium_max_translation_m', np.inf))
                max_rotation = float(config.get('confidence_medium_max_rotation_deg', np.inf))
                if np.hypot(dx, dy) > max_translation or abs(rot) > max_rotation:
                    use_identity = True
                    action = 'identity_medium_magnitude'

        if use_identity:
            dx = dy = rot = 0.0
            selected_score = identity_score
        else:
            selected_score = float(best_score)
        independent_geometry = rigid_geometry(row.geometry, dx, dy, rot)

        if diagnostics is not None:
            diagnostics.append({
                'building_id': row.building_id,
                'osm_uid': row.get('osm_uid', np.nan),
                'candidate_uid': row.get('candidate_uid', np.nan),
                'source': source,
                'stage': 'registration',
                'reason': 'selected',
                'registration_action': action,
                'registration_confidence': confidence,
                'identity_score': identity_score,
                'best_score': float(best_score),
                'second_best_score': float(second_score) if np.isfinite(second_score) else np.nan,
                'best_minus_identity': score_gain,
                'best_minus_second': margin,
                'selected_score': selected_score,
                'image_term': best_details.get('image_term', np.nan),
                'dsm_term': best_details.get('dsm_term', np.nan),
                'second_image_term': second_details.get('image_term', np.nan),
                'second_dsm_term': second_details.get('dsm_term', np.nan),
                **({f'{prefix}{field}': detail.get(field, np.nan)
                    for prefix, detail in (('identity_', identity_details), ('best_', best_details), ('second_', second_details))
                    for field in ('roof_ring_contrast_m', 'roof_ring_term', 'valid_roof_support_ratio',
                                  'valid_ring_support_ratio', 'roof_sample_count', 'ring_sample_count')}
                   if config.get('roof_ring_contrast', {}).get('enabled', False) else {}),
                'translation_norm_m': float(np.hypot(dx, dy)),
                'rotation_abs_deg': float(abs(rot)),
                'valid_optical_support_ratio': optical_ratio,
                'valid_dsm_support_ratio': dsm_ratio,
                'identity_valid_optical_support_ratio': identity_details.get('valid_optical_support_ratio', np.nan),
                'identity_valid_dsm_support_ratio': identity_details.get('valid_dsm_support_ratio', np.nan),
                'best_valid_optical_support_ratio': optical_ratio,
                'best_valid_dsm_support_ratio': dsm_ratio,
                'candidate_count': len(ranked),
                # Geometry snapshots are diagnostic-only.  They let the
                # object lifecycle separate the independent decision from
                # the optional consensus pass without changing behaviour.
                'independent_geometry_wkb': independent_geometry.wkb_hex,
            })

        # 应用平移与旋转 (score, dx, dy, rot)
        result.at[index, 'geometry'] = independent_geometry
        result.at[index, 'translation_x_m'] = dx
        result.at[index, 'translation_y_m'] = dy
        result.at[index, 'rotation_deg'] = rot
        result.at[index, 'registration_status'] = 'identity_retained' if use_identity else 'searched'
        result.at[index, 'registration_action'] = action
        result.at[index, 'registration_confidence'] = confidence
        result.at[index, 'identity_score'] = identity_score
        result.at[index, 'registration_score'] = selected_score
        result.at[index, 'registration_score_gain'] = score_gain
        result.at[index, 'registration_score_margin'] = margin
        result.at[index, 'valid_optical_support_ratio'] = optical_ratio
        result.at[index, 'valid_dsm_support_ratio'] = dsm_ratio
        result.at[index, 'runtime'] = time.perf_counter() - t0

    # 局部共识修正
    if config.get('use_consensus', False) and len(result):
        for field in ('translation_x_m', 'translation_y_m'):
            if field not in result:
                result[field] = np.nan
        result = local_consensus(buildings, result, dsm, image_gradient, project_xy, config,
                                 diagnostics=diagnostics)

    return result
