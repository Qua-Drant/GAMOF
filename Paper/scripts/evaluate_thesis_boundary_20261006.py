"""Evaluate the thesis-defined geometric errors on unchanged formal vectors.

RMSE is prediction-to-reference directed. AHD is the SUM (not half-sum)
of directed arc-length means. PoLiS uses actual, unclosed vertices and the
continuous opposite boundary. The archived IoU >= 0.5 TP associations are
reused; no model, matching, vector repair or simplification is executed.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon, MultiPolygon, box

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
from Code.geometry import metric_crs, rings
spec = importlib.util.spec_from_file_location('population_boundary', ROOT / 'Paper/scripts/evaluate_boundary_20261006.py')
population = importlib.util.module_from_spec(spec)
spec.loader.exec_module(population)
BUNDLE = ROOT / 'Archive/external_experiment_transfer_20261005'
HANDOFF = BUNDLE / 'external_comparison/final_handoff_20261004'
OUT = ROOT / 'results/thesis_boundary_evaluation_20261006'
SPACING = 0.5
REGIONS = ['Brooklyn', 'DanDong', 'GuangZhou']
COHORT_METHODS = ['M0', 'M1_final', 'he2023_reproduction', 'vargas2019_reproduction']
METRICS = ['directed_boundary_rmse_m', 'ahd_sum_m', 'polis_m']

def ring_coordinates(geom):
    """Preserve each ring's real vertices; omit ONLY its closing duplicate."""
    return [np.asarray(r.coords, dtype=float)[:, :2] for r in rings(geom)]

def boundary_samples(geom, spacing=SPACING):
    """Arc-length samples at kL/n, n=ceil(L/spacing), weighted by L/n.

    Each multipart/inner ring is sampled independently. This reproduces the
    archived sample convention while using vectorised exact line distances.
    """
    xy, weights = ([], [])
    for coords in ring_coordinates(geom):
        lengths = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        positive = lengths > 0
        starts, ends, lengths = (coords[:-1][positive], coords[1:][positive], lengths[positive])
        length = float(lengths.sum())
        if length <= 0:
            raise ValueError('Zero-length ring.')
        n = max(1, int(np.ceil(length / spacing)))
        arc = np.arange(n) * length / n
        cumulative = np.r_[0.0, np.cumsum(lengths)]
        ix = np.searchsorted(cumulative, arc, side='right') - 1
        fraction = (arc - cumulative[ix]) / lengths[ix]
        xy.append(starts[ix] + fraction[:, None] * (ends[ix] - starts[ix]))
        weights.append(np.full(n, length / n))
    return (np.concatenate(xy), np.concatenate(weights))

def vertices(geom):
    return np.concatenate([c[:-1] for c in ring_coordinates(geom)])

def pair_metrics(prediction, truth, spacing=SPACING):
    """Return three thesis errors plus explicit directional audit fields."""
    if prediction is None or truth is None:
        return {k: None for k in METRICS + ['mean_pred_to_truth_m', 'mean_truth_to_pred_m', 'reverse_rmse_m', 'ahd_half_m', 'symmetric_rmse_m']}
    px, pw = boundary_samples(prediction, spacing)
    tx, tw = boundary_samples(truth, spacing)
    pv, tv = (vertices(prediction), vertices(truth))
    dp = shapely.distance(shapely.points(px), truth.boundary)
    dt = shapely.distance(shapely.points(tx), prediction.boundary)
    vp = shapely.distance(shapely.points(pv), truth.boundary)
    vt = shapely.distance(shapely.points(tv), prediction.boundary)
    mp, mt = (float(np.average(dp, weights=pw)), float(np.average(dt, weights=tw)))
    qp, qt = (float(np.average(dp ** 2, weights=pw)), float(np.average(dt ** 2, weights=tw)))
    return dict(directed_boundary_rmse_m=float(np.sqrt(qp)), reverse_rmse_m=float(np.sqrt(qt)), ahd_sum_m=mp + mt, ahd_half_m=(mp + mt) / 2, polis_m=float((vp.mean() + vt.mean()) / 2), mean_pred_to_truth_m=mp, mean_truth_to_pred_m=mt, vertex_mean_pred_to_truth_m=float(vp.mean()), vertex_mean_truth_to_pred_m=float(vt.mean()), symmetric_rmse_m=float(np.sqrt((qp + qt) / 2)), pred_samples=len(px), truth_samples=len(tx), pred_vertices=len(pv), truth_vertices=len(tv), pred_rings=len(ring_coordinates(prediction)), truth_rings=len(ring_coordinates(truth)), pred_perimeter_m=float(pw.sum()), truth_perimeter_m=float(tw.sum()))

def analytic_checks():
    p = box(0, 0, 10, 10)
    same = pair_metrics(p, p)
    assert all((same[k] == 0 for k in METRICS))
    t = box(20, 0, 30, 10)
    shifted = pair_metrics(p, t, 0.01)
    assert np.isclose(shifted['directed_boundary_rmse_m'], np.sqrt(725 / 3), atol=2e-06)
    assert np.isclose(shifted['ahd_sum_m'], 30, atol=1e-12)
    assert np.isclose(shifted['polis_m'], 15, atol=1e-12)
    inner = box(2, 2, 8, 8)
    nested = pair_metrics(inner, p)
    assert nested['directed_boundary_rmse_m'] == 2 and nested['reverse_rmse_m'] > 2
    assert nested['symmetric_rmse_m'] > nested['directed_boundary_rmse_m']
    assert np.isclose(nested['ahd_sum_m'], 2 * nested['ahd_half_m'])
    sparse = box(0, 0, 10, 10)
    dense = Polygon([(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (10, 0), (10, 10), (0, 10)])
    assert sparse.equals(dense)
    a, b = (pair_metrics(sparse, t), pair_metrics(dense, t))
    assert np.isclose(a['directed_boundary_rmse_m'], b['directed_boundary_rmse_m'], atol=1e-12)
    assert np.isclose(a['ahd_sum_m'], b['ahd_sum_m'], atol=1e-12)
    assert not np.isclose(a['polis_m'], b['polis_m'])
    hole = Polygon(p.exterior.coords, [box(3, 3, 7, 7).exterior.coords])
    hollow = pair_metrics(hole, p)
    assert hollow['pred_rings'] == 2 and hollow['pred_vertices'] == 8
    assert hollow['directed_boundary_rmse_m'] > 0 and hollow['polis_m'] > 0
    assert same['pred_vertices'] == 4
    multip = MultiPolygon([p, box(20, 20, 25, 25)])
    assert pair_metrics(multip, multip)['pred_rings'] == 2
    assert all((v is None for v in pair_metrics(None, p).values()))
    assert np.isclose(boundary_samples(hole)[1].sum(), hole.length)
    for g in [p, hole, multip, dense]:
        for step in [0.25, 0.5, 1.0]:
            xy, wt = boundary_samples(g, step)
            assert len(xy) == len(wt) and np.all(wt > 0) and (np.max(wt) <= step + 1e-12)
            assert np.isclose(wt.sum(), g.length, atol=1e-12)
    return {k: 'pass' for k in ['identical', 'known_translation', 'directed_not_symmetric', 'ahd_sum_normalisation', 'redundant_vertex_sensitive_polis', 'holes', 'closure_vertex_not_repeated', 'multipart', 'missing_pair_na', 'arc_length_conservation']}

def json_native(value):
    if isinstance(value, dict):
        return {k: json_native(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_native(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if pd.isna(value):
        return None
    return value

def evaluate():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = analytic_checks()
    primary = pd.read_csv(HANDOFF / 'primary_regional.csv')
    boundary = pd.read_csv(ROOT / 'results/boundary_evaluation_20261006/primary_regional_boundary.csv')
    if len(primary) != 42 or len(boundary) != 42:
        raise ValueError('Expected 14 methods by 3 regions.')

    def audit_source(path, package=False):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    for path in [ROOT / 'Paper/reference2.pdf', ROOT / 'Code/evaluation.py', ROOT / 'Code/geometry.py', ROOT / 'Paper/scripts/evaluate_boundary_20261006.py', ROOT / 'results/boundary_evaluation_20261006/primary_regional_boundary.csv']:
        audit_source(path)
    audit_source(HANDOFF / 'primary_regional.csv', True)
    audit_source(HANDOFF / 'fixed_correction.csv', True)
    pairs, summaries, validations, convergence, cohort_pairs, cohort_summary = ([], [], [], [], [], [])
    priority = ['M1_final', 'M0', 'rsbuilding', 'sam3', 'he2023_reproduction']
    methods = priority + [m for m in primary.method.unique() if m not in priority]
    fixed = pd.read_csv(HANDOFF / 'fixed_correction.csv')
    for region in REGIONS:
        area = primary.query('region == @region').set_index('method')
        cfg = json.loads(_metadata_file(BUNDLE / area.loc['M1_final', 'source']).read_text(encoding='utf-8'))
        crs = cfg['crs']
        metric_crs(crs)
        roi_path = ROOT / 'Dataset/regions' / region / 'split_regions.gpkg'
        audit_source(roi_path)
        metadata_path = BUNDLE / 'Dataset/metadata.csv'
        audit_source(metadata_path, True)
        metadata = pd.read_csv(metadata_path)
        test_splits = metadata.loc[metadata.region.eq(region) & ~metadata.split.eq('brooklyn_dev'), 'split'].unique()
        roi_frame = gpd.read_file(roi_path).to_crs(crs)
        roi = roi_frame.loc[roi_frame.split.isin(test_splits)].geometry.union_all()
        truth_path = BUNDLE / 'study_20260929/truth' / region / 'truth.gpkg'
        truth = population.prepare(truth_path, crs=crs, id_field=cfg['evaluation']['truth_id_field'], roi=roi, layer='T_auto')
        tg = truth.set_index('_id').geometry.to_dict()
        audit_source(truth_path, True)
        region_predictions = {}
        region_pair_lookup = {}
        for method in methods:
            started = time.perf_counter()
            original = area.loc[method]
            metric_path = BUNDLE / original.source
            pred_path = metric_path.parent / 'buildings.gpkg'
            instance_path = metric_path.with_name('T_auto_instances.csv')
            metric = json.loads(_metadata_file(metric_path).read_text(encoding='utf-8'))
            ev = metric['evaluation']
            if ev['roi_object_policy'] != 'representative_point_complete' or ev['object_boundary_policy'] != 'reference_core' or ev['deduplicate'] != 'exact':
                raise ValueError('Unexpected formal object protocol.')
            if ev['boundary_spacing_m'] != SPACING or ev['matching_iou'] != 0.5:
                raise ValueError('Archived sampling spacing is not 0.5 m.')
            pred = population.prepare(pred_path, crs=crs, id_field=ev['prediction_id_field'], roi=roi)
            pg = pred.set_index('_id').geometry.to_dict()
            archived = pd.read_csv(instance_path, dtype={'prediction_id': str, 'gt_id': str})
            if set(pg) != set(archived.prediction_id.dropna()) or set(tg) != set(archived.gt_id.dropna()):
                raise ValueError(f'Formal ROI population changed: {region}/{method}.')
            tp = archived.query("object_status == 'TP'").copy()
            if len(tp) != int(original.n_matched) or len(pg) != int(original.n_final_unique) or len(tg) != int(original.n_gt):
                raise ValueError('Denominators differ.')
            if not np.isclose(2 * len(tp) / (len(pg) + len(tg)), original.object_f1, atol=1e-12, rtol=0):
                raise ValueError('Archived object F1 differs.')
            method_rows = []
            errors = {k: 0.0 for k in ['symmetric_rmse', 'ahd_half', 'polis']}
            selected = set(np.linspace(0, len(tp) - 1, min(20, len(tp)), dtype=int).tolist()) if len(tp) else set()
            for index, item in enumerate(tp.itertuples(index=False)):
                pg_i, tg_i = (pg[item.prediction_id], tg[item.gt_id])
                row = dict(method=method, region=region, truth='T_auto', prediction_id=item.prediction_id, gt_id=item.gt_id, match_iou=float(item.match_iou), object_status='TP', spacing_m=SPACING, **pair_metrics(pg_i, tg_i))
                for key, field, old in [('symmetric_rmse', 'symmetric_rmse_m', item.boundary_rmse), ('ahd_half', 'ahd_half_m', item.ahd), ('polis', 'polis_m', item.polis)]:
                    errors[key] = max(errors[key], abs(row[field] - float(old)))
                if index in selected:
                    fine = pair_metrics(pg_i, tg_i, 0.25)
                    convergence.append(dict(method=method, region=region, prediction_id=item.prediction_id, gt_id=item.gt_id, **{f'{k}_abs_change': abs(row[k] - fine[k]) for k in METRICS}, **{f'{k}_0_50m': row[k] for k in METRICS}, **{f'{k}_0_25m': fine[k] for k in METRICS}))
                method_rows.append(row)
            if any((v > 1e-07 for v in errors.values())):
                raise ValueError(f'Archived geometric metric reproduction failed: {region}/{method}: {errors}')
            pairs.extend(method_rows)
            lookup = {(r['prediction_id'], r['gt_id']): r for r in method_rows}
            if method in COHORT_METHODS:
                region_predictions[method] = pg
                region_pair_lookup[method] = lookup
            merged = boundary.query('region == @region and method == @method').iloc[0].to_dict()
            means = {k: float(np.mean([r[k] for r in method_rows])) if method_rows else None for k in METRICS}
            summary = merged | dict(matched_geometry_n=len(tp), sampling_max_m=SPACING, **means)
            summary['directed_rmse_valid_n'] = summary['ahd_sum_valid_n'] = summary['polis_valid_n'] = len(tp)
            summary['archived_symmetric_rmse_m'] = float(tp.boundary_rmse.mean()) if len(tp) else None
            summary['archived_half_ahd_m'] = float(tp.ahd.mean()) if len(tp) else None
            summaries.append(summary)
            validations.append(dict(method=method, region=region, memberships_equal=True, n_prediction=len(pg), n_truth=len(tg), tp=len(tp), archived_metric_max_abs_error=errors, elapsed_s=time.perf_counter() - started))
            for path in [metric_path, pred_path, instance_path]:
                audit_source(path, True)
            pd.DataFrame(pairs).to_csv(OUT / 'per_pair.csv', index=False)
            pd.DataFrame(summaries).to_csv(OUT / 'regional_geometry_metrics.csv', index=False)
            print(f'{region}/{method}: TP={len(tp)}; RMSE={means[METRICS[0]]}; AHD={means[METRICS[1]]}; PoLiS={means[METRICS[2]]}; {time.perf_counter() - started:.1f}s', flush=True)
        baseline = fixed.query('region == @region and method == "M1_final"').iloc[0]
        frozen_pairs_path = BUNDLE / baseline.source
        frozen_pairs = pd.read_csv(frozen_pairs_path, dtype={'osm_id': str, 'gt_id': str})
        baseline_ids = set(zip(frozen_pairs.osm_id, frozen_pairs.gt_id))
        if len(baseline_ids) != int(baseline.fixed_pairs):
            raise ValueError('Duplicate fixed pairs.')
        audit_source(frozen_pairs_path, True)
        baseline_objects = []
        for row in frozen_pairs.itertuples(index=False):
            baseline_objects.append((row.osm_id, row.gt_id))
        fixed_records = {}
        for method in COHORT_METHODS:
            started = time.perf_counter()
            reported = fixed.query('region == @region and method == @method').iloc[0]
            queue_path = BUNDLE / reported.source
            queue = pd.read_csv(queue_path, dtype={'osm_id': str, 'gt_id': str})
            if set(zip(queue.osm_id, queue.gt_id)) != baseline_ids:
                raise ValueError('Fixed cohort pair IDs differ.')
            audit_source(queue_path, True)
            pg = region_predictions[method]
            method_fixed = []
            for osm_id, gt_id in baseline_objects:
                exists = osm_id in pg
                values = pair_metrics(pg.get(osm_id), tg[gt_id])
                entry = dict(method=method, region=region, truth='T_auto', osm_id=osm_id, gt_id=gt_id, retained=exists, cohort_original_n=len(baseline_objects), spacing_m=SPACING, **values)
                method_fixed.append(entry)
            expected_deleted = int(reported.deleted_pairs)
            actual_deleted = sum((not r['retained'] for r in method_fixed))
            if actual_deleted != expected_deleted:
                raise ValueError(f'Fixed deletions differ for {method}/{region}: {actual_deleted} vs {expected_deleted}')
            fixed_records[method] = method_fixed
            cohort_pairs.extend(method_fixed)
            valid = [r for r in method_fixed if r['retained']]
            baseline_by_id = {r['osm_id']: r for r in fixed_records['M0']}
            paired_baseline = [baseline_by_id[r['osm_id']] for r in valid]
            result = dict(method=method, region=region, truth='T_auto', cohort_original_n=len(method_fixed), retained_n=len(valid), deleted_n=actual_deleted, retention_rate=len(valid) / len(method_fixed), archived_mean_iou_full_cohort=float(reported.mean_iou))
            for k in METRICS:
                result[f'{k}_mean_retained'] = float(np.mean([r[k] for r in valid])) if valid else None
                result[f'{k}_baseline_mean_same_retained'] = float(np.mean([r[k] for r in paired_baseline])) if valid else None
                result[f'{k}_mean_paired_change'] = float(np.mean([r[k] - b[k] for r, b in zip(valid, paired_baseline)])) if valid else None
                result[f'{k}_baseline_mean_full_cohort'] = float(np.mean([r[k] for r in fixed_records['M0']]))
            cohort_summary.append(result)
            print(f'Fixed {region}/{method}: original={len(method_fixed)} retained={len(valid)} deleted={actual_deleted}; {time.perf_counter() - started:.1f}s', flush=True)
        pd.DataFrame(cohort_pairs).to_csv(OUT / 'fixed_cohort_per_pair.csv', index=False, na_rep='NA')
        pd.DataFrame(cohort_summary).to_csv(OUT / 'fixed_cohort_geometry_metrics.csv', index=False, na_rep='NA')
    frame = pd.DataFrame(summaries)
    macro_columns = ['area_f1', 'global_iou', 'object_precision', 'object_recall', 'object_f1', 'boundary_f1', 'balanced_score', *METRICS]
    macro = frame.groupby('method')[macro_columns].mean()
    macro['regions_with_matched_geometry'] = frame.groupby('method').matched_geometry_n.apply(lambda s: int((s > 0).sum()))
    macro['matched_pairs_total'] = frame.groupby('method').matched_geometry_n.sum()
    macro.sort_values('balanced_score', ascending=False).to_csv(OUT / 'macro_geometry_metrics.csv', na_rep='NA')
    convergence_frame = pd.DataFrame(convergence)
    convergence_frame.to_csv(OUT / 'sampling_convergence.csv', index=False)
    audit = dict(reference_pdf_pages=[40, 41, 43, 44], reviewed_equations=[25, 26, 27], thesis_sampling_explicit=False, protocol='Thesis-directed RMSE, AHD sum, actual-vertex PoLiS on archived formal IoU >= 0.5 matched pairs.', directed_rmse_definition='sqrt(weighted mean of squared prediction-sample to continuous reference-boundary distances)', ahd_definition='weighted prediction-to-reference mean + weighted reference-to-prediction mean; no 1/2', polis_definition='half-sum of unweighted actual non-closing vertex-to-continuous opposite boundary means', sampling='All outer/inner rings and multipart components; kL/n with n=ceil(L/0.5m) and weight L/n; no vector simplification.', geometry_population='Same representative-point complete test ROI and exact geometry deduplication as archived evaluations; Brooklyn development excluded.', regional_aggregation='Arithmetic mean of per-pair values over the same archived TP cohort for all three geometry metrics.', macro_aggregation='Three-region equal-weight mean. NA if no TP; do not rank incomplete geometry macros.', fixed_cohort='All original M0 matched IDs kept. Missing outputs are NA, never zero. Retained means and paired changes are conditional; retention/deletions are displayed. No unmatched-object success claim.', old_metrics_relationship='Archived boundary_rmse is symmetric root-mean-square (different from thesis equation 25); archived ahd equals half of thesis equation 26 under this sampling; archived polis reproduces equation 27.', analytic_checks=checks, regional_checks=validations, convergence_summary={k: dict(n=len(convergence_frame), max_abs_change=float(convergence_frame[f'{k}_abs_change'].max()), mean_abs_change=float(convergence_frame[f'{k}_abs_change'].mean())) for k in METRICS}, imported_data_modified=False, inference_training_or_matching_run=False)
    (OUT / 'thesis_geometry_evaluation_metadata.json').write_text(json.dumps(json_native(audit), indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print(f'COMPLETE: {len(summaries)} region-method groups; {len(pairs)} formal TP pairs; {len(cohort_pairs)} fixed-cohort entries.', flush=True)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--analytic-only', action='store_true')
    args = parser.parse_args()
    if args.analytic_only:
        print(json.dumps(analytic_checks(), indent=2))
    else:
        evaluate()
