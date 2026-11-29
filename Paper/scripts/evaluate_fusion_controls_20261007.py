"""Output-only, identical-prior fusion controls for the frozen GAMOF study.

No extraction, inference, training, parameter selection or geometry repair is
performed. The original OSM is retained in full and disjoint model predictions
are appended. A predefined 10% candidate-area overlap sensitivity uses exactly
the same inputs and rules for SAM3 and RSBuilding. Formal metrics reproduce the
frozen test ROI, area-union contract and one-to-one maximum-total-IoU matching.
"""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import sys
import time
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import box

def _metadata_file(path):
    path = Path(path)
    if path.exists():
        return path
    old = path.with_name(path.name.replace('_metadata.json', '_audit.json'))
    if old.exists():
        return old
    old = path.with_name(path.name.replace('_metadata.json', '_audit_manifest.json'))
    return old if old.exists() else path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from Code.evaluation import prepare, match_pairs
from Code.geometry import exact_unique, metric_crs
from Code.metrics import area_metrics

def import_local(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
boundary = import_local('fusion_population_boundary', ROOT / 'Paper/scripts/evaluate_boundary_20261006.py')
geometry = import_local('fusion_thesis_geometry', ROOT / 'Paper/scripts/evaluate_thesis_boundary_20261006.py')
BUNDLE = ROOT / 'Archive/external_experiment_transfer_20261005'
HANDOFF = BUNDLE / 'external_comparison/final_handoff_20261004'
OUT = ROOT / 'results/paper_strengthening_20261007/fusion_controls'
REGIONS = ['Brooklyn', 'DanDong', 'GuangZhou']
BASELINES = ['M0', 'M1_final', 'sam3', 'rsbuilding']
MODEL_METHODS = ['sam3', 'rsbuilding']
OVERLAP_LIMITS = [0.0, 0.1]

def formal(frame, roi):
    selected = frame.loc[frame.geometry.representative_point().covered_by(roi)].copy()
    return exact_unique(selected).reset_index(drop=True)

def overlap_fraction(candidates, prior):
    """Area overlapped by the UNION of original OSM, divided by candidate area.

    No truth access occurs in this function. Touching at the boundary has zero
    overlap area. Unioning local prior polygons avoids double counting overlap.
    """
    fractions = np.zeros(len(candidates))
    for i, candidate in enumerate(candidates.geometry):
        indices = prior.sindex.query(candidate, predicate='intersects')
        if len(indices):
            local_union = prior.geometry.iloc[indices].union_all()
            fractions[i] = candidate.intersection(local_union).area / candidate.area
    return fractions

def fuse(prior, candidates, fractions, limit, model):
    selected = fractions <= limit
    kept = candidates.loc[selected].copy()
    prior_rows = gpd.GeoDataFrame({'building_id': 'prior:' + prior['_id'].astype(str), 'original_id': prior['_id'].astype(str), 'source': 'OSM', 'geometry': prior.geometry}, crs=prior.crs)
    addition_rows = gpd.GeoDataFrame({'building_id': 'addition:' + kept['_id'].astype(str), 'original_id': kept['_id'].astype(str), 'source': model, 'geometry': kept.geometry}, crs=prior.crs)
    combined = gpd.GeoDataFrame(pd.concat([prior_rows, addition_rows], ignore_index=True), crs=prior.crs)
    combined = exact_unique(combined).reset_index(drop=True)
    combined = prepare(combined, str(prior.crs), 'building_id')
    assert combined.source.eq('OSM').sum() == len(prior)
    preserved = combined.loc[combined.source.eq('OSM')].set_index('original_id')
    assert all((preserved.loc[uid].geometry.equals(geom) for uid, geom in zip(prior['_id'], prior.geometry)))
    added = combined.loc[combined.source.eq(model)].set_index('original_id')
    assert all((added.loc[uid].geometry.equals(geom) for uid, geom in zip(kept['_id'], kept.geometry)))
    return combined

def area_context(prior, truth, roi, baseline):
    """Cache invariant coverage sets; derive new coverage without repeated unions."""
    pu = prior.geometry.union_all().intersection(roi)
    tu = truth.geometry.union_all().intersection(roi)
    actual = dict(tp_area=pu.intersection(tu).area, fp_area=pu.difference(tu).area, fn_area=tu.difference(pu).area)
    differences = {k: float(actual[k] - baseline[k]) for k in actual}
    assert np.allclose(list(actual.values()), [baseline[k] for k in actual], rtol=1e-10, atol=1e-06), differences
    return {'prior_union': pu, 'truth_union': tu, 'roi': roi, 'baseline_area': actual, 'baseline_area_differences_m2': differences}

def incremental_area(frame, context):
    additions = frame.loc[~frame.source.eq('OSM')]
    au = additions.geometry.union_all().intersection(context['roi'])
    extra = au.difference(context['prior_union'])
    extra_tp = extra.intersection(context['truth_union']).area
    extra_fp = extra.difference(context['truth_union']).area
    base = context['baseline_area']
    tp, fp, fn = (base['tp_area'] + extra_tp, base['fp_area'] + extra_fp, base['fn_area'] - extra_tp)
    assert fn >= -1e-06
    fn = max(0.0, fn)
    return {'iou': tp / (tp + fp + fn), 'precision': tp / (tp + fp), 'recall': tp / (tp + fn), 'f1': 2 * tp / (2 * tp + fp + fn), 'tp_area': tp, 'fp_area': fp, 'fn_area': fn}

def nearest_distances(xy, target):
    """Same exact point-to-segment query as canonical population BF1."""
    distances = np.full(len(xy), np.inf)
    if not len(target):
        return distances
    tree = target.attrs.get('_boundary_segment_tree')
    if tree is None:
        segments = []
        for geom in target.geometry:
            for ring in boundary.rings(geom):
                coords = np.asarray(ring.coords, dtype=float)[:, :2]
                positive = np.any(coords[:-1] != coords[1:], axis=1)
                segments.append(np.stack([coords[:-1][positive], coords[1:][positive]], axis=1))
        tree = shapely.STRtree(shapely.linestrings(np.concatenate(segments)))
        target.attrs['_boundary_segment_tree'] = tree
    for start in range(0, len(xy), boundary.CHUNK):
        stop = min(len(xy), start + boundary.CHUNK)
        indices, values = tree.query_nearest(shapely.points(xy[start:stop]), max_distance=2.0, return_distance=True, all_matches=False)
        distances[start + indices[0]] = values
    return distances

def boundary_context(prior, truth, truth_samples, baseline_rows):
    tx, tw = truth_samples
    prior_dist = nearest_distances(tx, prior)
    archived = baseline_rows.set_index('tolerance_m')
    checks = {}
    for tolerance in boundary.TOLERANCES:
        found = float(tw[prior_dist <= tolerance + 1e-10].sum())
        expected = float(archived.loc[tolerance, 'reference_within_tolerance_length_m'])
        assert np.isclose(found, expected, rtol=1e-12, atol=1e-06), (found, expected, tolerance)
        checks[str(tolerance)] = found - expected
    assert np.isclose(tw.sum(), archived.reference_boundary_length_m.iloc[0], rtol=1e-12, atol=1e-06)
    return {'truth': truth, 'truth_samples': truth_samples, 'prior_reference_distances': prior_dist, 'archived_prior': archived, 'prior_recall_reproduction_differences_m': checks}

def incremental_boundary(pred, context):
    """Boundary of an instance population is a multiset of complete rings.

    Adding unchanged objects leaves the prior precision numerator unchanged.
    Reference recall uses the minimum of prior and added-boundary distances.
    This is valid even in the 10% polygon-overlap sensitivity: rings are not
    unioned for BF1, consistent with the canonical evaluator.
    """
    added = pred.loc[~pred.source.eq('OSM')].copy()
    ax, aw = boundary.samples(added)
    hits_a = boundary.near_lengths(ax, aw, context['truth'])
    tx, tw = context['truth_samples']
    nearest = np.minimum(context['prior_reference_distances'], nearest_distances(tx, added))
    rows = []
    for i, tolerance in enumerate(boundary.TOLERANCES):
        old = context['archived_prior'].loc[tolerance]
        lp = float(old.prediction_boundary_length_m + aw.sum())
        lt = float(tw.sum())
        hp = float(old.prediction_within_tolerance_length_m + hits_a[i])
        ht = float(tw[nearest <= tolerance + 1e-10].sum())
        precision, recall = (hp / lp if lp else 0.0, ht / lt if lt else 0.0)
        rows.append(dict(tolerance_m=tolerance, boundary_precision=precision, boundary_recall=recall, boundary_f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0, prediction_boundary_length_m=lp, reference_boundary_length_m=lt, prediction_within_tolerance_length_m=hp, reference_within_tolerance_length_m=ht, prediction_samples=int(old.prediction_samples) + len(ax), reference_samples=len(tx)))
    return rows

def score(frame, truth, roi_frame, *, region, method, truth_samples=None, with_boundaries=False, archived_area=None, fresh_area=None, bf_context=None, geometry_cache=None, target=None, main_callback=None, compute_geometry=True):
    roi = roi_frame.geometry.union_all()
    area_order = 'clip each polygon then union (canonical evaluator)'
    area = None
    if archived_area is not None:
        area = {'iou': archived_area['global_iou'], 'precision': archived_area['area_precision'], 'recall': archived_area['area_recall'], 'f1': archived_area['area_f1'], 'tp_area': archived_area['tp_area'], 'fp_area': archived_area['fp_area'], 'fn_area': archived_area['fn_area']}
        area_order = 'archived baseline area reused; not for current fresh owner statistics'
    if fresh_area is not None:
        area = fresh_area
        area_order = 'fresh set-equivalent incremental coverage: prior union + (addition union minus prior union)'
    try:
        if area is None:
            area = area_metrics(frame, truth, crs=str(truth.crs), coverage=roi_frame, _prepared=True)
    except shapely.errors.GEOSException:
        pu = frame.geometry.union_all().intersection(roi)
        tu = truth.geometry.union_all().intersection(roi)
        tp, fp, fn = (pu.intersection(tu).area, pu.difference(tu).area, tu.difference(pu).area)
        area = {'iou': tp / (tp + fp + fn), 'precision': tp / (tp + fp), 'recall': tp / (tp + fn), 'f1': 2 * tp / (2 * tp + fp + fn), 'tp_area': tp, 'fp_area': fp, 'fn_area': fn}
        area_order = 'union complete polygons then clip (set-equivalent GEOS fallback)'
    p, t = (formal(frame, roi), formal(truth, roi))
    pairs = match_pairs(p, t, 0.5)
    matched_p, matched_t = ({i for i, _, _ in pairs}, {j for _, j, _ in pairs})
    rows = [dict(prediction_id=p.iloc[i]._id, gt_id=t.iloc[j]._id, object_status='TP', match_iou=iou, prediction_source=p.iloc[i].get('source')) for i, j, iou in pairs]
    rows += [dict(prediction_id=p.iloc[i]._id, gt_id=None, object_status='FP', match_iou=None, prediction_source=p.iloc[i].get('source')) for i in range(len(p)) if i not in matched_p]
    rows += [dict(prediction_id=None, gt_id=t.iloc[j]._id, object_status='FN', match_iou=None, prediction_source=None) for j in range(len(t)) if j not in matched_t]
    record = dict(method=method, region=region, truth='T_auto', area_operation_order=area_order, n_gt=len(t), n_final_unique=len(p), n_matched=len(pairs), n_fp=len(p) - len(pairs), n_fn=len(t) - len(pairs), global_iou=area['iou'], area_precision=area['precision'], area_recall=area['recall'], area_f1=area['f1'], tp_area=area['tp_area'], fp_area=area['fp_area'], fn_area=area['fn_area'], object_precision=len(pairs) / len(p) if len(p) else 0.0, object_recall=len(pairs) / len(t), object_f1=2 * len(pairs) / (len(p) + len(t)))
    instances = pd.DataFrame(rows)
    if target is not None:
        instances.to_csv(target / 'T_auto_instances.csv', index=False)
        print(f'{region} {method} object matches ready: {len(p)} predictions, {len(pairs)} TP', flush=True)
    sensitivities, geometry_rows = ([], [])
    if with_boundaries:
        started = time.perf_counter()
        print(f'{region} {method} BF1 starting', flush=True)
        bf_rows = incremental_boundary(p, bf_context) if bf_context else boundary.boundary_scores(p, t, truth_samples)
        sensitivities = [record | item for item in bf_rows]
        main = [r for r in sensitivities if r['tolerance_m'] == 1.0][0]
        record.update({k: main[k] for k in main if k not in record})
        if main_callback is not None:
            main_callback(record)
        print(f"{region} {method} BF1 ready in {time.perf_counter() - started:.1f}s: {record['boundary_f1']:.6f}", flush=True)
        if not compute_geometry:
            return (record, instances, sensitivities, [], p)
        reused = 0
        for i, j, iou in pairs:
            pr, gt = (p.iloc[i], t.iloc[j])
            cache_key = (region, 'M0' if pr.get('source') == 'OSM' else pr.get('source'), pr.get('original_id'), gt['_id'])
            if geometry_cache is not None and cache_key in geometry_cache:
                values = geometry_cache[cache_key]
                reused += 1
            else:
                values = geometry.pair_metrics(pr.geometry, gt.geometry)
            geometry_rows.append(dict(region=region, method=method, prediction_id=p.iloc[i]._id, gt_id=t.iloc[j]._id, match_iou=iou, geometry_origin='unchanged source and same reference cached' if geometry_cache is not None and cache_key in geometry_cache else 'fresh pair calculation', **values))
        for metric in geometry.METRICS:
            record[metric] = float(np.mean([r[metric] for r in geometry_rows])) if geometry_rows else None
        record['matched_geometry_n'] = len(geometry_rows)
        record['matched_geometry_reused_n'] = reused
    return (record, instances, sensitivities, geometry_rows, p)

def analytic_checks():
    prior = prepare(gpd.GeoDataFrame({'building_id': ['prior'], 'geometry': [box(0, 0, 10, 10)]}, crs='EPSG:32618'), 'EPSG:32618', 'building_id')
    candidates = prepare(gpd.GeoDataFrame({'building_id': ['same', 'touch', 'overlap', 'far'], 'geometry': [box(0, 0, 10, 10), box(10, 0, 20, 10), box(9.5, 0, 19.5, 10), box(30, 0, 40, 10)]}, crs=prior.crs), str(prior.crs), 'building_id')
    fraction = overlap_fraction(candidates, prior)
    by_id = dict(zip(candidates._id, fraction))
    assert by_id == {'far': 0.0, 'overlap': 0.05, 'same': 1.0, 'touch': 0.0}
    strict = fuse(prior, candidates, fraction, 0.0, 'test')
    relaxed = fuse(prior, candidates, fraction, 0.1, 'test')
    assert len(strict) == 3 and len(relaxed) == 4
    truth = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10), box(11, 0, 20, 10), box(30, 0, 40, 10)], crs=prior.crs)
    roi_rows = gpd.GeoDataFrame(geometry=[box(-100, -100, 100, 100)], crs=prior.crs)
    base_area = area_metrics(prior, truth, crs=str(prior.crs), coverage=roi_rows, _prepared=True)
    context = area_context(prior, truth, roi_rows.geometry.iloc[0], base_area)
    bf = boundary_context(prior, truth, boundary.samples(truth), pd.DataFrame(boundary.boundary_scores(prior, truth)))
    for fused in [strict, relaxed]:
        computed = incremental_area(fused, context)
        canonical = area_metrics(fused, truth, crs=str(prior.crs), coverage=roi_rows, _prepared=True)
        assert all((np.isclose(computed[k], canonical[k], atol=1e-12, rtol=0) for k in ['precision', 'recall', 'f1', 'iou', 'tp_area', 'fp_area', 'fn_area']))
        optimized = incremental_boundary(fused, bf)
        full = boundary.boundary_scores(fused, truth)
        assert all((np.isclose(a[k], b[k], atol=1e-12, rtol=0) for a, b in zip(optimized, full) for k in ['boundary_precision', 'boundary_recall', 'boundary_f1']))
    return {'no_overlap_and_touching_acceptance': 'pass', 'positive_overlap_suppression': 'pass', 'predefined_10_percent_sensitivity': 'pass', 'prior_geometry_preservation': 'pass', 'incremental_area_equals_canonical_area': 'pass', 'incremental_bf1_equals_full_population_bf1': 'pass'}

def main():
    raise RuntimeError("Historical full-region statistics are retired. Use the current selected-owner statistics in results/20261015_owner_restatistics_v1; do not regenerate publication tables from old metrics.")
    OUT.mkdir(parents=True, exist_ok=True)
    audit = {'status': 'running', 'analytic_checks': analytic_checks(), 'definition': {'prior': 'frozen M0 full regional vectors', 'candidate_methods': MODEL_METHODS, 'overlap_fraction': 'candidate intersection original OSM union area / candidate area', 'acceptance_limits_predefined': OVERLAP_LIMITS, 'prior_preserved': True, 'candidate_geometry_preserved': True, 'deduplication': 'exact topology', 'inference_or_training': False, 'truth_used_for_fusion': False, 'parameter_selection': False}, 'inputs': {}, 'baseline_reproduction': []}
    source = pd.read_csv(HANDOFF / 'primary_regional.csv')
    old_boundary = pd.read_csv(ROOT / 'results/boundary_evaluation_20261006/primary_regional_boundary.csv')
    old_geometry = pd.read_csv(ROOT / 'results/thesis_boundary_evaluation_20261006/regional_geometry_metrics.csv')
    tolerance_path = ROOT / 'results/boundary_evaluation_20261006/boundary_tolerance_sensitivity.csv'
    old_sensitivity = pd.read_csv(tolerance_path)
    pairs_path = ROOT / 'results/thesis_boundary_evaluation_20261006/per_pair.csv'
    pair_table = pd.read_csv(pairs_path, dtype={'prediction_id': str, 'gt_id': str})
    fields = [c for c in pair_table.columns if c not in ['method', 'region', 'truth', 'prediction_id', 'gt_id', 'match_iou', 'object_status', 'spacing_m']]
    geometry_cache = {(r['region'], r['method'], r['prediction_id'], r['gt_id']): {k: r[k] for k in fields} for r in pair_table.query("method in ['M0','sam3','rsbuilding']").to_dict('records')}
    metadata_path = BUNDLE / 'Dataset/metadata.csv'
    metadata = pd.read_csv(metadata_path)
    regional, sensitivity, all_pairs, completion, candidate_audit = ([], [], [], [], [])
    for region in REGIONS:
        began = time.perf_counter()
        source_rows = source.query('region == @region').set_index('method')
        config_path = BUNDLE / source_rows.loc['M1_final', 'source']
        config = json.loads(_metadata_file(config_path).read_text(encoding='utf-8'))
        crs = config['crs']
        metric_crs(crs)
        roi_path = ROOT / 'Dataset/regions' / region / 'split_regions.gpkg'
        split_names = metadata.loc[metadata.region.eq(region) & ~metadata.split.eq('brooklyn_dev'), 'split'].unique()
        roi_rows = gpd.read_file(roi_path).to_crs(crs)
        roi_rows = roi_rows.loc[roi_rows['split'].isin(split_names)].copy()
        roi = roi_rows.geometry.union_all()
        truth_path = BUNDLE / 'study_20260929/truth' / region / 'truth.gpkg'
        truth = prepare(gpd.read_file(truth_path, layer='T_auto'), crs, config['evaluation']['truth_id_field'])
        t = formal(truth, roi)
        truth_samples = boundary.samples(t)
        frames = {}
        for model in BASELINES:
            metrics_path = BUNDLE / source_rows.loc[model, 'source']
            pred_path = metrics_path.parent / 'buildings.gpkg'
            instance_path = metrics_path.parent / 'T_auto_instances.csv'
            metrics = json.loads(_metadata_file(metrics_path).read_text(encoding='utf-8'))
            ev = metrics['evaluation']
            assert ev['matching_iou'] == 0.5 and ev['roi_object_policy'] == 'representative_point_complete'
            assert ev['object_boundary_policy'] == 'reference_core' and ev['deduplicate'] == 'exact'
            for path in [metrics_path, pred_path, instance_path]:
                audit['inputs'][path.relative_to(ROOT).as_posix()] = str(path)
            frame = prepare(gpd.read_file(pred_path), crs, ev['prediction_id_field'])
            frames[model] = frame
            reproduced, instances, _, _, _ = score(frame, truth, roi_rows, region=region, method=model, archived_area=metrics)
            original = source_rows.loc[model]
            names = ['area_precision', 'area_recall', 'area_f1', 'global_iou', 'object_precision', 'object_recall', 'object_f1']
            differences = {k: float(reproduced[k] - original[k]) for k in names}
            assert np.allclose([reproduced[k] for k in names], original[names].to_numpy(float), atol=1e-12, rtol=0), (region, model, differences)
            for k in ['n_gt', 'n_final_unique', 'n_matched', 'n_fp', 'n_fn']:
                assert reproduced[k] == int(original[k]), (region, model, k)
            archived = pd.read_csv(instance_path, dtype={'prediction_id': str, 'gt_id': str})
            a = archived.query("object_status == 'TP'").sort_values(['prediction_id', 'gt_id'])
            b = instances.query("object_status == 'TP'").sort_values(['prediction_id', 'gt_id'])
            assert list(zip(a.prediction_id, a.gt_id)) == list(zip(b.prediction_id, b.gt_id))
            assert np.allclose(a.match_iou.to_numpy(float), b.match_iou.to_numpy(float), atol=1e-12, rtol=0)
            old_b = old_boundary.query('method == @model and region == @region').iloc[0]
            old_g = old_geometry.query('method == @model and region == @region').iloc[0]
            for k in ['boundary_precision', 'boundary_recall', 'boundary_f1'] + geometry.METRICS:
                reproduced[k] = old_g[k] if k in geometry.METRICS else old_b[k]
            reproduced['matched_geometry_n'] = reproduced['n_matched']
            reproduced['evaluation_origin'] = 'object matching freshly reproduced; area, boundary and geometry historical archived evaluation reused'
            reproduced['model'] = model
            reproduced['overlap_limit'] = None
            regional.append(reproduced)
            audit['baseline_reproduction'].append(dict(region=region, method=model, status='pass', exact_tp_pair_ids=True, object_tolerance=1e-12, area_origin='historical formal archived baseline', n_gt=reproduced['n_gt'], n_pred=reproduced['n_final_unique'], n_tp=reproduced['n_matched']))
            print(f"{region} {model} baseline reproduced: {reproduced['n_final_unique']} predictions, {reproduced['n_matched']} TP", flush=True)
            (OUT / 'baseline_reproduction.json').write_text(json.dumps(audit['baseline_reproduction'], indent=2), encoding='utf-8')
        prior = exact_unique(frames['M0']).reset_index(drop=True)
        print(f'{region} invariant area coverage starting', flush=True)
        ac = area_context(prior, truth, roi, source_rows.loc['M0'])
        print(f'{region} invariant area coverage ready; reference-to-prior boundary distances starting', flush=True)
        baseline_bf = old_sensitivity.query("method == 'M0' and region == @region")
        bc = boundary_context(formal(prior, roi), t, truth_samples, baseline_bf)
        audit.setdefault('invariant_context_checks', []).append(dict(region=region, prior_area_differences_m2=ac['baseline_area_differences_m2'], prior_recall_differences_m=bc['prior_recall_reproduction_differences_m']))
        print(f'{region} invariant boundary context ready', flush=True)
        fixed_path = BUNDLE / source_rows.loc['M0', 'source']
        fixed_path = fixed_path.parent / 'fixed_cohorts.csv'
        fixed = pd.read_csv(fixed_path, dtype={'building_id': str})
        missing = set(fixed.loc[fixed.cohort.eq('M'), 'building_id'])
        assert set(fixed.building_id) == set(t._id)
        for model in MODEL_METHODS:
            candidates = exact_unique(frames[model]).reset_index(drop=True)
            fractions = overlap_fraction(candidates, prior)
            for i, row in candidates.iterrows():
                candidate_audit.append(dict(region=region, model=model, candidate_id=row['_id'], prior_overlap_fraction=float(fractions[i]), formal_test_object=bool(row.geometry.representative_point().covered_by(roi)), accepted_strict=bool(fractions[i] <= 0.0), accepted_overlap10=bool(fractions[i] <= 0.1)))
            for limit in OVERLAP_LIMITS:
                method = f'osm_plus_{model}' + ('' if limit == 0.0 else '_overlap10')
                print(f'{region} {method} fusion starting: {int((fractions <= limit).sum())} of {len(candidates)} full-map candidates accepted', flush=True)
                frame = fuse(prior, candidates, fractions, limit, model)
                target = OUT / 'regional' / region / method
                target.mkdir(parents=True, exist_ok=True)
                frame.drop(columns=['_id']).to_file(target / 'buildings.gpkg', driver='GPKG', index=False)
                print(f'{region} {method} incremental area starting', flush=True)
                fresh = incremental_area(frame, ac)
                print(f'{region} {method} incremental area ready', flush=True)

                def save_main(row):
                    pd.DataFrame(regional + [row | {'model': model, 'overlap_limit': limit}]).to_csv(OUT / 'regional_metrics.csv', index=False)
                record, instances, sensitivities, geometry_rows, p = score(frame, truth, roi_rows, region=region, method=method, truth_samples=truth_samples, with_boundaries=True, fresh_area=fresh, bf_context=bc, geometry_cache=geometry_cache, target=target, main_callback=save_main)
                record.update(model=model, overlap_limit=limit, evaluation_origin='fresh output-only evaluation', full_prior_n=len(prior), full_candidate_n=len(candidates), full_accepted_n=int((fractions <= limit).sum()), formal_prior_n=int(p.source.eq('OSM').sum()), formal_addition_n=int(p.source.eq(model).sum()))
                added_tp = instances.query("object_status == 'TP' and prediction_source == @model")
                recovered = int(added_tp.gt_id.isin(missing).sum())
                n_new = record['formal_addition_n']
                completion.append(dict(region=region, method=method, overlap_limit=limit, n_new=n_new, n_new_matched=len(added_tp), n_missing_truth=len(missing), n_missing_recovered=recovered, new_precision=len(added_tp) / n_new if n_new else None, missing_precision=recovered / n_new if n_new else None, missing_recall=recovered / len(missing), missing_f1=2 * recovered / (n_new + len(missing))))
                regional.append(record)
                sensitivity.extend(sensitivities)
                all_pairs.extend(geometry_rows)
                instances.to_csv(target / 'T_auto_instances.csv', index=False)
                (target / 'metrics.json').write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
                print(f"{region} {method}: area F1 {record['area_f1']:.6f}, object F1 {record['object_f1']:.6f}, BF1 {record['boundary_f1']:.6f}; additions {n_new}", flush=True)
                pd.DataFrame(regional).to_csv(OUT / 'regional_metrics.csv', index=False)
                pd.DataFrame(completion).to_csv(OUT / 'completion_metrics.csv', index=False)
        print(f'{region} completed in {time.perf_counter() - began:.1f} s (evaluation time only)', flush=True)
    pd.DataFrame(sensitivity).to_csv(OUT / 'boundary_tolerance_sensitivity.csv', index=False)
    pd.DataFrame(all_pairs).to_csv(OUT / 'geometry_per_pair.csv', index=False)
    pd.DataFrame(candidate_audit).to_csv(OUT / 'candidate_acceptance_audit.csv', index=False)
    metrics = pd.DataFrame(regional)
    fields = ['global_iou', 'area_precision', 'area_recall', 'area_f1', 'object_precision', 'object_recall', 'object_f1', 'boundary_precision', 'boundary_recall', 'boundary_f1'] + geometry.METRICS
    metrics.groupby('method', sort=False)[fields].mean().reset_index().to_csv(OUT / 'macro_metrics.csv', index=False)
    audit['status'] = 'pass'
    audit['fairness_limits'] = ['Output-level append-only control; no sensor alignment or contour refinement.', 'Strict disjointness suppresses candidates even for small overlaps with misplaced OSM; 10% sensitivity is predefined.', 'The model outputs retain their original preprocessing, vectorisation and training provenance.', 'A shared output rule does not equalise backbone training data or claimed inference cost.', 'Conditional per-TP geometry averages use different TP populations; common-pair analysis is separate.', 'Durations printed by this script describe metric evaluation, never model inference.']
    (OUT / 'evaluation_metadata.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8')
    print('PASS: existing-output fusion controls and scientific metric checks completed', flush=True)
if __name__ == '__main__':
    main()
