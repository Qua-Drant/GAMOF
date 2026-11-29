"""Read-only 10.8-style statistics from the completed formal predictions.

No inference, matching, optimization, configuration edits or geometry repair.
Only four tidy CSVs are written; all populations and associations remain those
of the completed formal evaluation. Source paths are resolved portably here.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path, PurePosixPath
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from Code.evaluation import prepare
from Code.experiments.sam3_backbone import evaluate_development_v2 as canonical

REGIONS = ('Brooklyn', 'DanDong', 'GuangZhou')
TRUTHS = ('T_auto', 'T_existing', 'T_part')
VIEWS = ('single_instance', 'geometry_grouped_v1')
EPSILON = 1e-6
GEOMETRY_FIELDS = ('directed_boundary_rmse_m', 'ahd_sum_m', 'polis_m')
_THESIS = None


def resolve_path(value):
    """Resolve saved POSIX paths recorded on another machine without altering records."""
    text = str(value).replace('\\', '/')
    path = Path(text)
    if path.exists():
        return path.resolve()
    if '/GAMOF_Building/' in text:
        text = text.split('/GAMOF_Building/', 1)[1]
    elif PurePosixPath(text).is_absolute() and '/results/' in text:
        text = 'results/' + text.split('/results/', 1)[1]
    return (ROOT / text).resolve()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def _flag(value):
    return isinstance(value, (bool, np.bool_)) and bool(value) or str(value).strip().lower() == 'true'


def read_cases(root):
    root = resolve_path(root)
    cases = pd.read_csv(root / 'case_registry.csv', keep_default_na=False)
    if cases.duplicated(['region', 'method']).any() or len(cases) != 66:
        raise ValueError('The completed 66-case formal registry is required')
    return cases.to_dict('records')


def formal_population(frame, roi):
    """The original representative-point, complete-polygon, exact-dedup view."""
    return canonical.fusion.formal(frame, roi)


def load_matches(root, region, method, truth='T_auto', view='single_instance'):
    path = resolve_path(root) / 'evaluation' / region / method / truth / view / 'matches.csv'
    data = pd.read_csv(path, dtype={'prediction_id': str, 'gt_id': str})
    if not data.object_status.isin(['TP', 'FP', 'FN']).all():
        raise ValueError(f'Invalid saved object status: {path}')
    tp = data.loc[data.object_status.eq('TP')]
    if tp.gt_id.duplicated().any() or tp.prediction_id.duplicated().any() or not tp.match_iou.ge(.5).all():
        raise ValueError(f'Invalid saved one-to-one associations: {path}')
    return data


def _prepare_vector(path, crs, id_field='building_id', layer=''):
    frame = gpd.read_file(resolve_path(path), **({'layer': layer} if layer else {}))
    frame = prepare(frame, crs or str(frame.crs), id_field)
    frame['building_id'] = frame['_id']
    return frame


def load_context(root, region):
    """Full-input area vectors and separately selected object populations."""
    root = resolve_path(root)
    protocol = _read_json(root / 'protocol.json')
    inputs = protocol['region_inputs'][region]
    roi_frame = gpd.read_file(resolve_path(inputs['roi_path']))
    crs = str(roi_frame.crs)
    roi = roi_frame.geometry.union_all()
    prior = _prepare_vector(inputs['prior_path'], crs)
    native = _prepare_vector(inputs['native_path'], crs)
    truth_full = _prepare_vector(inputs['truth_path'], crs, layer='T_auto')
    truth = formal_population(truth_full, roi)
    raw_matches = load_matches(root, region, 'raw_osm')
    folder = root / 'evaluation' / region / 'raw_osm/T_auto/single_instance'
    cohorts = pd.read_csv(folder / 'fixed_reference_cohorts.csv', dtype={'gt_id': str})
    if cohorts.gt_id.duplicated().any() or set(cohorts.gt_id) != set(truth['_id']):
        raise ValueError('Saved coverage cohorts differ from the fixed T_auto population')
    fixed_pairs = raw_matches.loc[raw_matches.object_status.eq('TP'),
                                  ['prediction_id', 'gt_id', 'match_iou']].copy()
    return {'root': root, 'region': region, 'protocol': protocol, 'inputs': inputs,
            'roi_frame': roi_frame, 'roi': roi, 'crs': crs, 'prior': prior, 'native': native,
            'truth_full': truth_full, 'truth': truth, 'formal_truth': truth,
            'raw_matches': raw_matches, 'cohorts': cohorts, 'fixed_pairs': fixed_pairs}


def load_prediction(row, context):
    frame = gpd.read_file(resolve_path(row['vector_path']),
        **({'layer': row['vector_layer']} if row.get('vector_layer') else {}))
    if row.get('owner_filter') == 'selected_original_owner':
        if 'owner_tile_id' not in frame:
            raise ValueError('Saved original owner metadata is required')
        frame = frame.loc[frame.owner_tile_id.astype(str).isin(context['inputs']['tiles'])].copy()
    elif row.get('owner_filter', '') not in ('', 'none'):
        raise ValueError('Unknown saved owner-selection policy')
    frame = prepare(frame, context['crs'], row.get('prediction_id_field') or 'building_id')
    frame['building_id'] = frame['_id']
    return frame


def pair_values(prediction, reference, cache=None):
    """Thesis-directed RMSE, summed AHD and vertex PoLiS, at 0.5m spacing."""
    global _THESIS
    if prediction is None or reference is None:
        return {key: None for key in GEOMETRY_FIELDS}
    key = (prediction.wkb, reference.wkb)
    if cache is not None and key in cache:
        return cache[key]
    if _THESIS is None:
        source = ROOT / 'Paper/scripts/evaluate_thesis_boundary_20261006.py'
        spec = importlib.util.spec_from_file_location('formal_statistics_thesis_geometry', source)
        _THESIS = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_THESIS)
    result = _THESIS.pair_metrics(prediction, reference, spacing=.5)
    if cache is not None:
        cache[key] = result
    return result


def _source(root, region, method, name, truth='T_auto', view='single_instance'):
    return str(root / 'evaluation' / region / method / truth / view / name)


def _entry(row, table, cohort, metric, value, *, n=None, numerator=None, unit='count',
           definition, sources, **extra):
    return {'region': row['region'], 'method': row['method'], 'role': row['role'],
        'table': table, 'truth': 'T_auto', 'prediction_view': 'single_instance', 'cohort': cohort,
        'metric': metric, 'value': value, 'numerator': numerator, 'denominator': n,
        'unit': unit, 'definition': definition, 'source_provenance': '|'.join(map(str, sources)),
        'configuration_selected': _flag(row.get('configuration_selected')),
        'epsilon_iou': EPSILON, 'new_matching': False, 'pipeline_rerun': False, **extra}


def _validate_matches(frame, context, matches, row):
    population = formal_population(frame, context['roi'])
    predicted = matches.loc[matches.object_status.ne('FN'), 'prediction_id']
    references = matches.loc[matches.object_status.ne('FP'), 'gt_id']
    if (predicted.isna().any() or references.isna().any() or predicted.duplicated().any()
            or references.duplicated().any() or set(predicted) != set(population['_id'])
            or set(references) != set(context['truth']['_id'])):
        raise ValueError(f'Saved matching population differs: {row["region"]}/{row["method"]}')
    return population


def cohort_rows(row, frame, context, matches):
    root, region, method = context['root'], context['region'], row['method']
    folder = root / 'evaluation' / region / method / 'T_auto/single_instance'
    result = []
    population = _validate_matches(frame, context, matches, row)
    tp = matches.loc[matches.object_status.eq('TP')]
    tp_by_gt = tp.set_index('gt_id')
    detected = set(tp.gt_id)
    fixed_gt = set(context['fixed_pairs'].gt_id)
    missing = set(context['cohorts'].loc[context['cohorts'].original_osm_coverage.lt(.1), 'gt_id'])
    shared = [folder / 'matches.csv', resolve_path(row['vector_path']),
              context['root'] / 'inputs' / region / 'prior.gpkg',
              root / 'evaluation' / region / 'raw_osm/T_auto/single_instance/fixed_reference_cohorts.csv']

    if _flag(row.get('fixed_prior_identity_diagnostics')):
        pairs_path = folder / 'fixed_prior_pairs.csv'
        pairs = pd.read_csv(pairs_path, dtype={'osm_id': str, 'gt_id': str})
        expected = set(zip(context['fixed_pairs'].prediction_id, context['fixed_pairs'].gt_id))
        if set(zip(pairs.osm_id, pairs.gt_id)) != expected or pairs.duplicated(['osm_id', 'gt_id']).any():
            raise ValueError('Fixed initial UID/GT pair queue changed')
        retained = pairs.retained_identity.map(_flag)
        delta = pairs.final_identity_iou.to_numpy(float) - pairs.original_iou.to_numpy(float)
        if not np.allclose(delta, pairs.iou_delta, rtol=0., atol=1e-12):
            raise ValueError('Saved fixed-pair IoU differences disagree')
        if not np.all(pairs.loc[~retained, 'final_identity_iou'].eq(0.)):
            raise ValueError('Deleted prior identities require zero fixed-pair IoU')
        n = len(pairs)
        source = [pairs_path]
        counts = {'fixed_pairs_n': n, 'retained_identity_n': int(retained.sum()),
            'deleted_identity_n': int((~retained).sum()), 'improved_n': int((delta > EPSILON).sum()),
            'degraded_including_deleted_n': int((delta < -EPSILON).sum()),
            'degraded_retained_n': int(((delta < -EPSILON) & retained).sum()),
            'unchanged_n': int((np.abs(delta) <= EPSILON).sum()),
            'roi_exit_n': int(pairs.roi_exit.map(_flag).sum()) if 'roi_exit' in pairs else None}
        for threshold, suffix in ((.05, '005'), (.10, '010')):
            counts[f'material_gain_{suffix}_n'] = int((delta >= threshold).sum())
            counts[f'material_loss_{suffix}_including_deleted_n'] = int((delta <= -threshold).sum())
        for key, count in counts.items():
            result.append(_entry(row, 'T3', 'fixed_original_raw_tp_identity_pairs', key, count, n=n,
                numerator=count, definition='Original Raw OSM one-to-one UID/GT pairs; deleted IoU=0; '
                'Imp delta>1e-6, Deg delta<-1e-6 includes deleted; ROI exit is not deletion; '
                'material gain/loss uses inclusive +/-0.05 or +/-0.10', sources=source))
        for key, values in (('mean_original_iou', pairs.original_iou),
                            ('mean_final_iou_zero_deleted', pairs.final_identity_iou), ('mean_iou_delta', delta)):
            result.append(_entry(row, 'T3', 'fixed_original_raw_tp_identity_pairs', key,
                float(np.mean(values)) if n else None, n=n, numerator=float(np.sum(values)), unit='IoU',
                definition='Arithmetic mean over the full original pair queue; missing original identity contributes zero final IoU',
                sources=source))
        for key, mask in (('self_iou_ge_05_n', pairs.self_detected_at_05.map(_flag)),
                          ('fixed_gt_detected_any_source_n', pairs.reference_detected_any_source.map(_flag)),
                          ('same_identity_standard_match_n', pairs.self_standard_match_to_original_reference.map(_flag))):
            result.append(_entry(row, 'T3', 'fixed_original_raw_tp_identity_pairs', key, int(mask.sum()),
                n=n, numerator=int(mask.sum()), definition='Distinct from retention: own fixed-pair IoU>=0.5, '
                'any-source global GT detection, or original UID/GT global one-to-one matching, respectively', sources=source))

    # T5 fixes reference identities, not the final prediction identities.
    initial_detected = fixed_gt & detected
    values = [float(tp_by_gt.loc[gt, 'match_iou']) if gt in detected else 0. for gt in sorted(fixed_gt)]
    for metric, value, numerator, unit in (
            ('fixed_initial_reference_n', len(fixed_gt), len(fixed_gt), 'count'),
            ('detected_any_source_n', len(initial_detected), len(initial_detected), 'count'),
            ('detection_rate', len(initial_detected) / len(fixed_gt) if fixed_gt else None, len(initial_detected), 'fraction'),
            ('mean_match_iou_zero_undetected', float(np.mean(values)) if values else None, float(np.sum(values)), 'IoU')):
        result.append(_entry(row, 'T5', 'initial_raw_tp_reference_ids', metric, value,
            n=len(fixed_gt), numerator=numerator, unit=unit, definition='Same Raw OSM TP GT IDs for every method; '
            'use saved final global one-to-one matching, any prediction source; undetected GT contributes IoU0', sources=shared))

    # Additions are new map identities, not merely rows carrying source=DL.
    prior_ids = set(context['prior']['building_id'])
    native_index = context['native'].set_index('building_id')
    added = population.loc[~population.building_id.isin(prior_ids)].copy()
    added_ids = set(added.building_id)
    added_tp = tp.loc[tp.prediction_id.isin(added_ids)]
    found = set(added_tp.gt_id) & missing
    n, m = len(added), len(missing)
    new_source_osm = int(added.source.astype(str).eq('OSM').sum()) if 'source' in added else 0
    new_source_dl = int(added.source.astype(str).eq('DL').sum()) if 'source' in added else 0
    native_ids = added_ids & set(native_index.index)
    added_index = added.set_index('building_id')
    exact_native = sum(added_index.at[uid, 'geometry'].wkb == native_index.at[uid, 'geometry'].wkb for uid in native_ids)
    replaced_path = folder / 'actual_native_replacements.csv'
    replacements = len(pd.read_csv(replaced_path)) if replaced_path.exists() else None
    checks = {'new_source_dl_n': new_source_dl, 'new_source_osm_n': new_source_osm,
              'new_source_other_or_missing_n': n - new_source_osm - new_source_dl,
              'new_identity_in_common_sam3_n': len(native_ids), 'new_exact_common_sam3_geometry_n': int(exact_native),
              'retained_osm_native_replacement_not_added_n': replacements}
    addition_definition = ('Canonical complete-polygon ROI prediction IDs outside original full P0 IDs. '
        'Retained OSM identities replaced by SAM3 are not additions. For standalone extractors these are '
        'all non-P0 predictions, a descriptive discovery population, not an updating operation.')
    t6 = [('new_identity_n', n, n, n, 'count'), ('new_all_reference_tp_n', len(added_tp), len(added_tp), n, 'count'),
          ('new_all_reference_precision', len(added_tp) / n if n else None, len(added_tp), n, 'fraction'),
          ('fixed_missing_reference_n', m, m, m, 'count'), ('missing_found_new_identity_n', len(found), len(found), m, 'count'),
          ('missing_only_precision', len(found) / n if n else None, len(found), n, 'fraction'),
          ('missing_recall_new_identity', len(found) / m if m else None, len(found), m, 'fraction'),
          ('missing_f1', 2 * len(found) / (n + m) if n + m else None, 2 * len(found), n + m, 'fraction')]
    for metric, value, numerator, denominator, unit in t6:
        result.append(_entry(row, 'T6', 'new_identities_and_fixed_missing', metric, value,
            n=denominator, numerator=numerator, unit=unit, definition=addition_definition +
            ' All-reference precision TP_new/N_new; missing precision Found_missing/N_new; '
            'missing recall Found_missing/N_missing; missing F1=2*Found_missing/(N_new+N_missing).', sources=shared,
            **checks))
    recovered = missing & detected
    for metric, value, unit in (('fixed_missing_reference_n', m, 'count'),
                               ('detected_any_source_n', len(recovered), 'count'),
                               ('missing_recall_any_source', len(recovered) / m if m else None, 'fraction')):
        result.append(_entry(row, 'T11', 'fixed_original_p0_coverage_lt_010', metric, value,
            n=m, numerator=m if metric == 'fixed_missing_reference_n' else len(recovered), unit=unit,
            definition='Every method uses the same complete final map and original P0 union/reference-area coverage<0.1; '
                       'any-source GT detection from the saved global matching; not additions-only', sources=shared))
    return result, population


def coverage_rows(row, context, matches):
    detected = set(matches.loc[matches.object_status.eq('TP'), 'gt_id'])
    coverage = context['cohorts']
    result = []
    for label, mask, definition in (
            ('missing_lt_010', coverage.original_osm_coverage.lt(.1), 'P0 union/reference area <0.10'),
            ('weak_010_to_lt_050', coverage.original_osm_coverage.ge(.1) & coverage.original_osm_coverage.lt(.5),
             '0.10 <= P0 union/reference area <0.50'),
            ('strong_ge_050', coverage.original_osm_coverage.ge(.5), 'P0 union/reference area >=0.50')):
        ids = set(coverage.loc[mask, 'gt_id'])
        found = len(ids & detected)
        result.append({'region': row['region'], 'method': row['method'], 'role': row['role'],
            'truth': 'T_auto', 'prediction_view': 'single_instance', 'coverage_bin': label,
            'reference_n': len(ids), 'detected_n': found, 'detection_rate': found / len(ids) if ids else None,
            'denominator': len(ids), 'definition': definition + '; global one-to-one matching BEFORE coverage stratification; '
                'pure coverage bins, not E/U labels; report detection rates only, no stratum precision/F1',
            'source_provenance': _source(context['root'], row['region'], row['method'], 'matches.csv') + '|' +
                _source(context['root'], row['region'], 'raw_osm', 'fixed_reference_cohorts.csv')})
    return result


def geometry_rows(cases, frames, context):
    root, region = context['root'], context['region']
    by_method = {row['method']: row for row in cases}
    primary = by_method['guarded_overlap']
    gt = context['truth'].set_index('_id')
    prior = context['prior'].set_index('building_id')
    main = frames['guarded_overlap'].set_index('building_id')
    cache, result = {}, []
    initial = context['fixed_pairs']
    retained = initial.loc[initial.prediction_id.isin(main.index)]
    before, after = [], []
    for pair in retained.itertuples():
        reference = gt.at[pair.gt_id, 'geometry']
        before.append(pair_values(prior.at[pair.prediction_id, 'geometry'], reference, cache))
        after.append(pair_values(main.at[pair.prediction_id, 'geometry'], reference, cache))
    sources = [root / 'inputs' / region / 'prior.gpkg', resolve_path(primary['vector_path']),
               root / 'evaluation' / region / 'raw_osm/T_auto/single_instance/matches.csv',
               resolve_path(context['inputs']['truth_path']),
               ROOT / 'Paper/scripts/evaluate_thesis_boundary_20261006.py']
    for metric in GEOMETRY_FIELDS:
        a = np.asarray([value[metric] for value in before], float)
        b = np.asarray([value[metric] for value in after], float)
        for endpoint, values in (('raw_osm', a), ('guarded_overlap', b), ('after_minus_before', b - a)):
            result.append(_entry(primary, 'T4', 'fixed_raw_tp_same_retained_uid_gt_pairs', metric,
                float(values.mean()) if len(values) else None, n=len(values), numerator=float(values.sum()), unit='m',
                definition='Same final-retained original Raw OSM UID/GT pairs before and after, including final IoU<0.5 '
                'and ROI exit; deleted boundary distance NA. Arithmetic per-object means, all rings/components, '
                '0.5m quadrature; directed prediction-to-GT RMSE, sum AHD without 1/2, actual-vertex PoLiS.',
                sources=sources, endpoint=endpoint, comparator='raw_osm', original_pair_n=len(initial),
                retained_pair_n=len(retained), deleted_pair_n=len(initial) - len(retained)))
    main_matches = load_matches(root, region, 'guarded_overlap')
    main_tp = main_matches.loc[main_matches.object_status.eq('TP')].set_index('gt_id')
    for comparator in ('sam3_native', 'rsbuilding'):
        other = frames[comparator].set_index('building_id')
        other_matches = load_matches(root, region, comparator)
        other_tp = other_matches.loc[other_matches.object_status.eq('TP')].set_index('gt_id')
        common = sorted(set(main_tp.index) & set(other_tp.index))
        values_a, values_b = [], []
        for uid in common:
            reference = gt.at[uid, 'geometry']
            values_a.append(pair_values(main.at[main_tp.at[uid, 'prediction_id'], 'geometry'], reference, cache))
            values_b.append(pair_values(other.at[other_tp.at[uid, 'prediction_id'], 'geometry'], reference, cache))
        for metric in GEOMETRY_FIELDS:
            a = np.asarray([value[metric] for value in values_a], float)
            b = np.asarray([value[metric] for value in values_b], float)
            for endpoint, values in (('guarded_overlap', a), (comparator, b), ('main_minus_comparator', a - b)):
                result.append(_entry(primary, 'T13', 'pairwise_common_tp_reference_ids', metric,
                    float(values.mean()) if len(values) else None, n=len(common), numerator=float(values.sum()), unit='m',
                    definition='Fixed GT-ID intersection of the two saved global TP sets; each method uses its own '
                    'saved matched prediction. No rematching or all-method intersection. Conditional geometry excludes FP/FN; '
                    'arithmetic per-object mean; 0.5m directed RMSE, summed AHD and actual-vertex PoLiS.',
                    sources=[resolve_path(primary['vector_path']), resolve_path(by_method[comparator]['vector_path']),
                             _source(root, region, 'guarded_overlap', 'matches.csv'), _source(root, region, comparator, 'matches.csv'),
                             resolve_path(context['inputs']['truth_path']),
                             ROOT / 'Paper/scripts/evaluate_thesis_boundary_20261006.py'],
                    endpoint=endpoint, comparator=comparator, main_all_tp_n=len(main_tp), comparator_all_tp_n=len(other_tp)))
    return result


def collect_region(root, region):
    context = load_context(root, region)
    cases = [row for row in read_cases(root) if row['region'] == region]
    cohort, coverage, frames = [], [], {}
    for row in cases:
        frame = load_prediction(row, context)
        matches = load_matches(root, region, row['method'])
        records, _ = cohort_rows(row, frame, context, matches)
        cohort.extend(records)
        coverage.extend(coverage_rows(row, context, matches))
        if row['method'] in {'guarded_overlap', 'sam3_native', 'rsbuilding'}:
            frames[row['method']] = frame
    geometry = geometry_rows(cases, frames, context)
    return cohort, geometry, coverage


def reference_grouping_rows(root):
    root = resolve_path(root)
    cases = read_cases(root)
    records, saved = [], {}
    for row in cases:
        for truth in TRUTHS:
            for view in VIEWS:
                path = root / 'evaluation' / row['region'] / row['method'] / truth / view / 'metrics.json'
                record = _read_json(path)
                if (record['method'] != row['method'] or record['region'] != row['region']
                        or record['truth'] != truth or record['prediction_view'] != view):
                    raise ValueError('Saved reference/view metric provenance differs')
                saved[row['region'], row['method'], truth, view] = record
    for row in cases:
        for truth in TRUTHS:
            for view in VIEWS:
                record = saved[row['region'], row['method'], truth, view]
                raw = saved[row['region'], 'raw_osm', truth, view]
                for metric in ('global_iou', 'area_precision', 'area_recall', 'area_f1', 'object_precision',
                               'object_recall', 'object_f1', 'boundary_precision', 'boundary_recall', 'boundary_f1'):
                    path = root / 'evaluation' / row['region'] / row['method'] / truth / view / 'metrics.json'
                    records.append({'region': row['region'], 'method': row['method'], 'role': row['role'],
                        'table': 'T16_reference_and_prediction_grouping_supplement', 'truth': truth,
                        'prediction_view': view, 'metric': metric, 'value': record[metric],
                        'raw_osm_value': raw[metric], 'difference_from_raw_osm': record[metric] - raw[metric],
                        'n_gt': record['n_gt'], 'n_prediction': record['n_final_unique'], 'n_tp': record['n_matched'],
                        'unit': 'fraction', 'configuration_selected': _flag(row.get('configuration_selected')),
                        'population_policy': 'Unchanged saved primary populations and associations; grouping view locks '
                            'original ROI population before geometry-only grouping, no second ROI filter or GT regrouping',
                        'area_origin': 'Saved clip-first full-input area metrics; exactly unchanged between prediction views',
                        'source_provenance': str(path), 'pipeline_rerun': False, 'new_matching': False})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'results/20261018_sam3_formal_v1')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    root, output = resolve_path(args.root), resolve_path(args.output)
    if not 1 <= args.workers <= 3:
        raise ValueError('Use one to three region workers')
    if output == root or not output.is_relative_to(root):
        raise ValueError('Statistics must be written to a distinct directory inside this formal result version')
    filenames = ('cohort_metrics.csv', 'geometry_metrics.csv', 'coverage_detection.csv', 'reference_grouping_metrics.csv')
    if any((output / name).exists() for name in filenames):
        raise FileExistsError('Completed scientific statistics are read-only; do not overwrite')
    summary = _read_json(root / 'summary/summary.json')
    if summary.get('status') != 'complete' or summary.get('pending_cases_n') != 0 or summary.get('metric_rows_n') != 396:
        raise ValueError('All 66 formal cases and 396 saved evaluations must be complete')
    if args.workers == 1:
        chunks = [collect_region(root, region) for region in REGIONS]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(collect_region, root, region) for region in REGIONS]
            chunks = [future.result() for future in futures]
    outputs = [pd.DataFrame([row for chunk in chunks for row in chunk[index]]) for index in range(3)]
    outputs.append(pd.DataFrame(reference_grouping_rows(root)))
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in zip(filenames, outputs):
        frame.to_csv(output / name, index=False, na_rep='NA')
    print(json.dumps({'status': 'complete', 'output': str(output),
        'rows': {name: len(frame) for name, frame in zip(filenames, outputs)},
        'inference': False, 'pipeline_rerun': False, 'new_matching': False}), flush=True)


if __name__ == '__main__':
    main()
