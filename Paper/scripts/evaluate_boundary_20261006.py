"""Population boundary evaluation of frozen, already exported regional maps.

All imported predictions, references and formal evaluations remain read-only.
BF1 includes the complete outer and inner boundaries of every formal ROI
object, including FP/FN objects. It is a boundary-location metric, not a second
object matching rule. Existing matched-pair boundary RMSE is retained separately.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon, box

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
from Code.geometry import exact_unique, metric_crs, rings
BUNDLE = ROOT / 'Archive/external_experiment_transfer_20261005'
HANDOFF = BUNDLE / 'external_comparison/final_handoff_20261004'
OUT = ROOT / 'results/boundary_evaluation_20261006'
TABLES = ROOT / 'Paper/GAMOF_Builiding/tables/revision_20261006'
OWNED_TABLE_NAMES = {'protocol', 'final_regional', 'final_correction', 'final_completion', 'final_regularization', 'final_truth_units', 'fixed_correction', 'fixed_missing', 'supplemental_fixed_correction', 'primary_regional_brooklyn', 'primary_regional_dandong', 'primary_regional_guangzhou'}
REGIONS = ['Brooklyn', 'DanDong', 'GuangZhou']
TOLERANCES = [0.5, 1.0, 2.0]
SPACING = 0.25
CHUNK = 100000

def samples(frame, spacing=SPACING):
    """Midpoint quadrature, constant arc-length weight on each ring interval."""
    xy, weights = ([], [])
    for geom in frame.geometry:
        for ring in rings(geom):
            coords = np.asarray(ring.coords, dtype=float)[:, :2]
            lengths = np.hypot(*np.diff(coords, axis=0).T)
            positive = lengths > 0
            starts = coords[:-1][positive]
            ends = coords[1:][positive]
            lengths = lengths[positive]
            length = float(lengths.sum())
            if length <= 0:
                raise ValueError('Zero-length ring encountered.')
            n = max(1, int(np.ceil(length / spacing)))
            arc = (np.arange(n) + 0.5) * length / n
            cumulative = np.r_[0.0, np.cumsum(lengths)]
            segment = np.searchsorted(cumulative, arc, side='right') - 1
            fraction = (arc - cumulative[segment]) / lengths[segment]
            xy.append(starts[segment] + fraction[:, None] * (ends[segment] - starts[segment]))
            weights.append(np.full(n, length / n))
    if not xy:
        return (np.empty((0, 2)), np.empty(0))
    return (np.concatenate(xy), np.concatenate(weights))

def near_lengths(xy, weights, target):
    """Exact nearest point-to-line distance; only the quadrature is sampled."""
    totals = np.zeros(len(TOLERANCES))
    if not len(target):
        return totals
    tree = target.attrs.get('_boundary_segment_tree')
    if tree is None:
        segments = []
        for geom in target.geometry:
            for ring in rings(geom):
                coords = np.asarray(ring.coords, dtype=float)[:, :2]
                positive = np.any(coords[:-1] != coords[1:], axis=1)
                segments.append(np.stack([coords[:-1][positive], coords[1:][positive]], axis=1))
        tree = shapely.STRtree(shapely.linestrings(np.concatenate(segments)))
        target.attrs['_boundary_segment_tree'] = tree
    for start in range(0, len(xy), CHUNK):
        stop = min(len(xy), start + CHUNK)
        points = shapely.points(xy[start:stop])
        indices, distances = tree.query_nearest(points, max_distance=max(TOLERANCES), return_distance=True, all_matches=False)
        local_weights = weights[start:stop][indices[0]]
        for i, tolerance in enumerate(TOLERANCES):
            totals[i] += float(local_weights[distances <= tolerance + 1e-10].sum())
    return totals

def boundary_scores(pred, truth, truth_samples=None, spacing=SPACING):
    try:
        px, pw = samples(pred, spacing)
        tx, tw = truth_samples if truth_samples is not None else samples(truth, spacing)
        lp, lt = (float(pw.sum()), float(tw.sum()))
        with ThreadPoolExecutor(max_workers=2) as pool:
            precision_pass = pool.submit(near_lengths, px, pw, truth)
            recall_pass = pool.submit(near_lengths, tx, tw, pred)
            hit_p, hit_t = (precision_pass.result(), recall_pass.result())
        records = []
        for i, tolerance in enumerate(TOLERANCES):
            precision = float(hit_p[i] / lp) if lp else 0.0
            recall = float(hit_t[i] / lt) if lt else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            records.append(dict(tolerance_m=tolerance, boundary_precision=precision, boundary_recall=recall, boundary_f1=f1, prediction_boundary_length_m=lp, reference_boundary_length_m=lt, prediction_within_tolerance_length_m=float(hit_p[i]), reference_within_tolerance_length_m=float(hit_t[i]), prediction_samples=len(px), reference_samples=len(tx)))
        return records
    finally:
        # Pandas 3 deep-copies attrs during ordinary row/column access.  Keep
        # this temporary STRtree within one BF1 call, including failure paths.
        pred.attrs.pop('_boundary_segment_tree', None)
        truth.attrs.pop('_boundary_segment_tree', None)

def prepare(path, *, crs, id_field, roi, layer=None):
    frame = gpd.read_file(path, layer=layer).to_crs(crs)
    valid = frame.geometry.notna() & ~frame.geometry.is_empty & frame.geometry.is_valid
    valid &= frame.geometry.geom_type.isin(['Polygon', 'MultiPolygon'])
    if not valid.all():
        raise ValueError(f'Explicit upstream geometry repair needed: {path}')
    if id_field:
        if id_field not in frame or frame[id_field].isna().any():
            raise ValueError(f'Missing evaluation IDs: {path}')
        frame['_id'] = frame[id_field].astype(str)
    else:
        frame['_id'] = [hashlib.sha256(g.normalize().wkb).hexdigest() for g in frame.geometry]
    if frame['_id'].duplicated().any() or frame['_id'].str.strip().eq('').any():
        raise ValueError(f'Duplicate/blank evaluation IDs: {path}')
    frame = frame.sort_values('_id', kind='stable').reset_index(drop=True)
    frame = frame.loc[frame.geometry.representative_point().covered_by(roi)].copy()
    frame = exact_unique(frame).reset_index(drop=True)
    return frame

def analytic_checks():
    base = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs='EPSG:32618')
    translated = gpd.GeoDataFrame(geometry=[box(20, 0, 30, 10)], crs=base.crs)
    same = boundary_scores(base, base)
    far = boundary_scores(base, translated)
    assert all((r['boundary_f1'] == 1 for r in same))
    assert all((r['boundary_f1'] == 0 for r in far))
    hole = Polygon(box(0, 0, 10, 10).exterior.coords, [box(3, 3, 7, 7).exterior.coords])
    hollow = gpd.GeoDataFrame(geometry=[hole], crs=base.crs)
    result = boundary_scores(hollow, base)[1]
    assert np.isclose(result['boundary_precision'], 40 / 56)
    assert np.isclose(result['boundary_recall'], 1)
    assert np.isclose(result['boundary_f1'], 5 / 6)
    extra = gpd.GeoDataFrame(geometry=[base.geometry.iloc[0], translated.geometry.iloc[0]], crs=base.crs)
    result = boundary_scores(extra, base)[1]
    assert np.isclose(result['boundary_precision'], 0.5) and np.isclose(result['boundary_f1'], 2 / 3)
    empty = gpd.GeoDataFrame(geometry=[], crs=base.crs)
    assert all((r['boundary_f1'] == 0 for r in boundary_scores(empty, base)))
    assert np.isclose(samples(hollow)[1].sum(), hollow.length.sum())
    return {'identical_square': 'pass', 'distant_square': 'pass', 'inner_ring_penalty': 'pass', 'unmatched_object_penalty': 'pass', 'empty_predictions': 'pass', 'arc_length_conservation': 'pass'}

def evaluate_all():
    OUT.mkdir(parents=True, exist_ok=True)
    primary = pd.read_csv(HANDOFF / 'primary_regional.csv')
    summary, all_records, audit_rows = ([], [], [])
    cached = pd.read_csv(OUT / 'primary_regional_boundary.csv') if (OUT / 'primary_regional_boundary.csv').exists() else pd.DataFrame()
    cached_sensitivity = pd.read_csv(OUT / 'boundary_tolerance_sensitivity.csv') if (OUT / 'boundary_tolerance_sensitivity.csv').exists() else pd.DataFrame()
    checks = analytic_checks()
    priority = ['M1_final', 'M0', 'rsbuilding', 'sam3', 'skysense_o', 'he2023_reproduction']
    methods = priority + [m for m in primary.method.unique() if m not in priority]
    for region in REGIONS:
        area = primary.query('region == @region').set_index('method')
        sample_path = BUNDLE / area.loc['M1_final', 'source']
        config = json.loads(_metadata_file(sample_path).read_text(encoding='utf-8'))
        crs = config['crs']
        metric_crs(crs)
        roi_path = ROOT / 'Dataset/regions' / region / 'split_regions.gpkg'
        metadata = pd.read_csv(BUNDLE / 'Dataset/metadata.csv')
        test_splits = metadata.loc[metadata.region.eq(region) & ~metadata.split.eq('brooklyn_dev'), 'split'].unique()
        split_regions = gpd.read_file(roi_path).to_crs(crs)
        roi = split_regions.loc[split_regions['split'].isin(test_splits)].geometry.union_all()
        truth_path = BUNDLE / 'study_20260929/truth' / region / 'truth.gpkg'
        truth = prepare(truth_path, crs=crs, id_field=config['evaluation']['truth_id_field'], roi=roi, layer='T_auto')
        truth_samples = samples(truth)
        for method in methods:
            started = time.perf_counter()
            original = area.loc[method]
            metrics_path = BUNDLE / original.source
            prediction_path = metrics_path.parent / 'buildings.gpkg'
            instances_path = metrics_path.with_name('T_auto_instances.csv')
            metric = json.loads(_metadata_file(metrics_path).read_text(encoding='utf-8'))
            ev = metric['evaluation']
            if ev['roi_object_policy'] != 'representative_point_complete' or ev['object_boundary_policy'] != 'reference_core' or ev['deduplicate'] != 'exact':
                raise ValueError(f'Unexpected object protocol: {metrics_path}')
            pred = prepare(prediction_path, crs=crs, id_field=ev['prediction_id_field'], roi=roi)
            archived = pd.read_csv(instances_path, dtype={'prediction_id': str, 'gt_id': str})
            expected_pred = set(archived.prediction_id.dropna())
            expected_truth = set(archived.gt_id.dropna())
            if set(pred._id) != expected_pred or set(truth._id) != expected_truth:
                raise ValueError(f'ROI object memberships disagree with archived evaluation: {method}, {region}')
            tp = archived.query("object_status == 'TP'")
            fp = archived.query("object_status == 'FP'")
            fn = archived.query("object_status == 'FN'")
            actual = [len(truth), len(pred), len(tp), len(fp), len(fn)]
            expected = [int(original[k]) for k in ['n_gt', 'n_final_unique', 'n_matched', 'n_fp', 'n_fn']]
            if actual != expected:
                raise ValueError(f'Object denominators disagree: {method}, {region}')
            op = len(tp) / len(pred) if len(pred) else 0.0
            ore = len(tp) / len(truth) if len(truth) else 0.0
            of1 = 2 * len(tp) / (len(pred) + len(truth)) if len(pred) + len(truth) else 0.0
            if not np.allclose([op, ore, of1], original[['object_precision', 'object_recall', 'object_f1']].to_numpy(dtype=float), atol=1e-12, rtol=0):
                raise ValueError('Object P/R/F1 reproduction failed.')
            rmse = float(tp.boundary_rmse.mean()) if len(tp) else None
            if len(tp) and (not np.isfinite(tp.boundary_rmse).all() or not np.isclose(rmse, metric['geometry']['boundary_rmse']['mean'], atol=1e-12, rtol=0)):
                raise ValueError('Matched RMSE source inconsistency.')
            reuse = pd.DataFrame()
            if len(cached) and len(cached_sensitivity):
                reuse = cached.query('method == @method and region == @region')
            if len(reuse) == 1 and float(reuse.iloc[0].spacing_m) == SPACING:
                records = cached_sensitivity.query('method == @method and region == @region').to_dict('records')
                if sorted((r['tolerance_m'] for r in records)) != TOLERANCES:
                    raise ValueError('Incomplete tolerance cache.')
                if not all((np.isclose(r['prediction_boundary_length_m'], pred.length.sum(), atol=1e-07, rtol=1e-12) and np.isclose(r['reference_boundary_length_m'], truth.length.sum(), atol=1e-07, rtol=1e-12) for r in records)):
                    raise ValueError('Boundary lengths changed relative to cached quadrature.')
            else:
                records = boundary_scores(pred, truth, truth_samples)
            for record in records:
                record.update(method=method, region=region, truth='T_auto', spacing_m=SPACING)
            all_records.extend(records)
            chosen = next((r for r in records if r['tolerance_m'] == 1))
            row = original.to_dict() | chosen | dict(matched_boundary_rmse_m=rmse, matched_boundary_rmse_n=len(tp))
            row['balanced_score'] = float((row['area_f1'] + row['object_f1'] + row['boundary_f1']) / 3)
            summary.append(row)
            audit_rows.append(dict(method=method, region=region, memberships_match_archived=True, formal_denominators=actual, object_metrics_reproduced=True, matched_rmse_reproduced=True, reused_identical_population_quadrature=bool(len(reuse)), boundary_evaluation_elapsed_s=time.perf_counter() - started))
            pd.DataFrame(summary).to_csv(OUT / 'primary_regional_boundary.csv', index=False)
            pd.DataFrame(all_records).to_csv(OUT / 'boundary_tolerance_sensitivity.csv', index=False)
            print(f"{region}/{method}: BF1={chosen['boundary_f1']:.6f}, matched_RMSE={rmse}, S={row['balanced_score']:.6f}; {time.perf_counter() - started:.1f}s", flush=True)
        del truth_samples
    frame = pd.DataFrame(summary)
    frame.groupby('method')[['area_f1', 'object_f1', 'boundary_f1', 'balanced_score']].mean().sort_values('balanced_score', ascending=False).to_csv(OUT / 'primary_macro_boundary.csv')
    audit = dict(protocol='Full population object-boundary BF1', primary_tolerance_m=1.0, sensitivity_tolerances_m=TOLERANCES, midpoint_spacing_max_m=SPACING, boundary_definition='All outer and inner polygon rings, no union or ROI clipping; same representative-point ROI membership and exact deduplication as formal object evaluation.', association='BF1 uses nearest distance to any target object boundary, independent of IoU. Formal object metrics and conditional BRMSE retain archived maximum-total-IoU one-to-one matching at IoU >= 0.5.', denominator='Boundary P/R denominator is total arc length of all selected prediction/reference rings respectively; FP/FN objects are included. BRMSE is the mean archived symmetric per-pair RMSE over TP pairs only.', rank_definition='Descending equal-weight arithmetic mean of area F1, object F1 and BF1 at 1 m; tie break object F1, then method name.', analytic_checks=checks, result_rows=audit_rows, import_files_modified=False, inference_or_training_run=False)
    (OUT / 'boundary_evaluation_metadata.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')

def build_tables():
    spec = importlib.util.spec_from_file_location('archived_table_helpers', ROOT / 'Paper/scripts/build_external_tables_v2_20261005.py')
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    frame = pd.read_csv(OUT / 'primary_regional_boundary.csv')
    if len(frame) != 42:
        raise ValueError('Boundary evaluation incomplete.')
    TABLES.mkdir(parents=True, exist_ok=True)
    old.OUT = TABLES
    data, audit = old.audit_inputs()
    for name in ['protocol', 'final_regional', 'final_correction', 'final_completion', 'final_regularization', 'final_truth_units']:
        for lang in ['en', 'zh']:
            source = ROOT / 'Paper/GAMOF_Builiding/figs/external_v2_20261005' / f'{name}_{lang}.tex'
            (TABLES / source.name).write_text(_metadata_file(source).read_text(encoding='utf-8'), encoding='utf-8')
    baseline_columns = ['area_precision', 'area_recall', 'area_f1', 'object_precision', 'object_recall', 'object_f1', 'boundary_f1', 'matched_boundary_rmse_m']
    baseline_rows = []
    for region, display in zip(REGIONS, old.NAMES['en']):
        subset = frame.query('region == @region and method in ["M0", "M1_final"]').sort_values('balanced_score', ascending=False)
        extrema = subset[baseline_columns].max()
        extrema['matched_boundary_rmse_m'] = subset.matched_boundary_rmse_m.min()
        for _, row in subset.iterrows():
            cells = [display, old.LABEL[row.method]]
            for key in baseline_columns:
                formatted = old.best(row[key], extrema[key], percent=key != 'matched_boundary_rmse_m')
                if key == 'matched_boundary_rmse_m':
                    formatted += f' ({int(row.matched_boundary_rmse_n)})'
                cells.append(formatted)
            baseline_rows.append(' & '.join(cells) + '\\\\')
        baseline_rows.append('\\addlinespace[2pt]')
    baseline_headings = ['Region & Method & \\multicolumn{3}{c}{Area (\\%)} & \\multicolumn{3}{c}{Object (\\%)} & \\multicolumn{2}{c}{Boundary}\\\\', '\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}', ' & & P & R & F1 & P & R & F1 & BF1 (\\%) & B-RMSE (m; TP)\\\\']
    for language in ['en', 'zh']:
        old.write_table('final_regional', language, 'Regional accuracy of OSM and GAMOF.' if language == 'en' else 'OSM与GAMOF的区域精度。', 'tab:regional', 'llrrrrrrrr', baseline_headings, baseline_rows, wide=True, note='BF1: 1 m tolerance. BRMSE: matched pairs. Bold: better within each regional pair.', comment='对象数量保留于评价数据与审计记录；各地区按三类F1等权均值降序。')
    macro = frame.groupby('method').balanced_score.mean().sort_values(ascending=False)
    old.METHODS = list(macro.index)
    for language in ['en', 'zh']:
        old.cohort_tables(data, language)
    correction_order = data['fixed_correction'].groupby('method').mean_iou.mean().sort_values(ascending=False).index.tolist()
    for language in ['en', 'zh']:
        path = TABLES / f'fixed_correction_{language}.tex'
        text = _metadata_file(path).read_text(encoding='utf-8')
        begin, rest = text.split('\\midrule', 1)
        body, end = rest.split('\\bottomrule', 1)
        rows = [line for line in body.splitlines() if ' & ' in line]
        keyed = {line.split(' & ', 1)[0]: line for line in rows}
        arranged = [keyed[old.LABEL[method]] for method in correction_order]
        path.write_text(begin + '\\midrule' + '\n' + '\n'.join(arranged) + '\n' + '\\bottomrule' + end, encoding='utf-8')
    columns = ['global_iou', 'area_f1', 'object_precision', 'object_recall', 'object_f1', 'boundary_f1', 'matched_boundary_rmse_m']
    for region, stem, names in zip(REGIONS, old.STEMS, zip(old.NAMES['en'], old.NAMES['zh'])):
        regional = frame.query('region == @region').sort_values(['balanced_score', 'object_f1', 'method'], ascending=[False, False, True]).set_index('method')
        extrema = regional[columns].max()
        extrema['matched_boundary_rmse_m'] = regional['matched_boundary_rmse_m'].min()
        lines = []
        for method, row in regional.iterrows():
            cells = [old.LABEL[method]]
            for key in columns:
                formatted = old.best(row[key], extrema[key], percent=key != 'matched_boundary_rmse_m')
                if key == 'matched_boundary_rmse_m':
                    formatted += f' ({int(row.matched_boundary_rmse_n)})'
                cells.append(formatted)
            lines.append(' & '.join(cells) + '\\\\')
        body = '\n'.join(['\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lrrrrrrr@{}}', '\\toprule', 'Method & \\multicolumn{2}{c}{Area (\\%)} & \\multicolumn{3}{c}{Object (\\%)} & \\multicolumn{2}{c}{Boundary}\\\\', '\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}', ' & IoU$\\uparrow$ & F1$\\uparrow$ & P$\\uparrow$ & R$\\uparrow$ & F1$\\uparrow$ & BF1 (\\%)$\\uparrow$ & B-RMSE$\\downarrow$ (m; TP)\\\\', '\\midrule', *lines, '\\bottomrule', '\\end{tabular*}', ''])
        (TABLES / f'primary_regional_{stem}_body.tex').write_text(body, encoding='utf-8')
        for language, display in zip(['en', 'zh'], names):
            caption = f'Comparison in {display}.' if language == 'en' else f'{display}的定量比较。'
            wrapper = '\n'.join(['% 共同英文表体；数值由既有地区输出计算和验证。', '\\begin{table*}[pos=t]', '\\centering', '\\caption{' + caption + '}', '\\label{tab:external_' + stem + '}', '\\begingroup', '\\fontsize{9}{10.8}\\selectfont', '\\setlength{\\tabcolsep}{3pt}', '\\renewcommand{\\arraystretch}{1.08}', '\\input{tables/revision_20261006/primary_regional_' + stem + '_body.tex}', '\\par\\vspace{2pt}{\\fontsize{7.5}{9}\\selectfont BF1: 1 m tolerance. BRMSE: matched pairs. Bold: best per column. $^{\\dagger}$ Independent reproduction.\\par}', '\\endgroup', '\\end{table*}', ''])
            (TABLES / f'primary_regional_{stem}_{language}.tex').write_text(wrapper, encoding='utf-8')
    for english in sorted(TABLES.glob('*_en.tex')):
        if english.stem.removesuffix('_en') not in OWNED_TABLE_NAMES:
            continue
        if english.name.startswith('primary_regional_'):
            continue
        text = _metadata_file(english).read_text(encoding='utf-8')
        body_match = re.search('\\\\begin\\{tabular\\*\\}.*?\\\\end\\{tabular\\*\\}', text, flags=re.S)
        if not body_match:
            raise ValueError(f'No table body found: {english}')
        common = body_match.group(0) + '\n'
        stem = english.stem.removesuffix('_en')
        common_path = TABLES / f'{stem}_body.tex'
        common_path.write_text(common, encoding='utf-8')
        note_match = re.search('\\\\end\\{tabular\\*\\}(.*?)\\\\endgroup', text, flags=re.S)
        english_note = note_match.group(1)
        for language in ['en', 'zh']:
            path = TABLES / f'{stem}_{language}.tex'
            translated = _metadata_file(path).read_text(encoding='utf-8')
            translated = re.sub('\\\\begin\\{tabular\\*\\}.*?\\\\end\\{tabular\\*\\}.*?(?=\\\\endgroup)', lambda _: '\\input{tables/revision_20261006/' + stem + '_body.tex}' + english_note, translated, flags=re.S)
            path.write_text(translated, encoding='utf-8')
    audit['operation'] = 'Publication of archived formal metrics and newly evaluated boundary scores from unchanged regional output geometry; no model inference or training.'
    audit['table_highlighting'] = 'Best unrounded regional metric: maximum for ratios/F1, minimum for conditional B-RMSE. TP sample counts are displayed but are not ranked.'
    audit['ranking_by_region'] = {r: frame.query('region == @r').sort_values('balanced_score', ascending=False).method.tolist() for r in REGIONS}
    audit['macro_ranking_for_missing_cohort'] = list(macro.index)
    audit['mean_iou_ranking_for_fixed_correction'] = correction_order
    audit['common_english_regional_bodies'] = True
    (TABLES / 'table_metadata.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('Completed boundary-enhanced regional tables.', flush=True)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables-only', action='store_true')
    args = parser.parse_args()
    if not args.tables_only:
        evaluate_all()
    build_tables()
