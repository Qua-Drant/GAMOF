"""Aggregate development evidence and explicitly requested saved-vector checks.

The comparison uses only the fixed development reference. The timing replay
reuses native candidates without neural inference or parameter selection.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
import sys
sys.path.insert(0, str(ROOT))
from Code.experiment import require_output_path

PRIMARY_METHODS = ["M0", "sam3_native", "osm_plus_sam3_native", "gamof_sam3_full", "osm_geometry_only_preserve_sam3"]
METRICS = ["area_f1", "object_f1", "boundary_f1"]
AREA_OPERATION = 'clip each polygon to ROI then union (Code.metrics.area_metrics)'




def finite_json(value):
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def write_json(path, value):
    # Explicit bytes give identical newline/encoding semantics on every host.
    Path(path).write_bytes((json.dumps(finite_json(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


def count(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{label} needs an explicit nonnegative integer count")
    return int(value)


def ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def mapping_record(provenance, *, tile_id, label, support_counts):
    mapping, dedup = provenance["mapping"], provenance["window_dedup"]
    native = count(provenance["native_instance_count"], "nonempty native instances")
    supported = count(provenance["supported_instance_count"], "image-supported instances")
    input_count = count(mapping["input_candidate_count"], "mapping input")
    mapped = count(mapping["mapped_candidate_count"], "mapped instances")
    rejected = count(mapping["rejected_candidate_count"], "mapping rejected")
    unusable = count(mapping["dem_unusable_count"], "unusable DEM mappings")
    fallback = count(mapping["coherent_roof_fallback_accepted_count"], "coherent fallback accepted")
    retained = count(dedup["retained_count_before_region_lock"], "window-dedup retained")
    common = count(provenance["common_candidate_count"], "post-region-lock common")
    if input_count != supported or mapped + rejected != input_count or not 0 <= retained <= mapped or not 0 <= common <= retained:
        raise ValueError(f"{tile_id}: mapping/window/region count conservation failed")
    if supported > native or fallback > unusable or unusable > input_count:
        raise ValueError(f"{tile_id}: native support or fallback denominator inconsistent")
    score_rejected = count(support_counts.get("rejected_score", 0), "score-rejected instances")
    image_rejected = count(support_counts.get("rejected_invalid_image_support", 0), "image-support rejected instances")
    support_accepted = count(support_counts.get("accepted", 0), "accepted source-support events")
    if support_accepted != supported or score_rejected + image_rejected + support_accepted != native:
        raise ValueError(f"{tile_id}: score/image-support audit event conservation failed")
    raw_masks = provenance.get("raw_native_mask_count")
    if raw_masks is not None:
        raw_masks = count(raw_masks, "raw official output masks")
        if raw_masks < native:
            raise ValueError("Raw native mask count below nonempty instance count")
    return {
        "label": label, "tile_id": tile_id, "mapping_policy": mapping["policy"],
        "common_state": provenance["common_state"], "raw_native_masks_n": raw_masks,
        "nonempty_native_instances_n": native, "score_passed_n": native - score_rejected,
        "score_and_image_supported_n": supported, "score_rejected_n": score_rejected,
        "image_support_rejected_n": image_rejected, "pre_mapping_rejected_n": native - supported,
        "mapping_input_n": input_count, "dem_mapping_unusable_n": unusable,
        "mapped_n": mapped, "mapping_rejected_n": rejected,
        "coherent_fallback_accepted_n": fallback,
        "window_dedup_retained_n": retained, "window_dedup_suppressed_n": mapped - retained,
        "post_region_lock_common_n": common,
        "possible_truncated_survivor_events_n": count(dedup["possible_truncated_survivor_count"], "truncation diagnostic events"),
        "whitelist_applied": bool(provenance.get("whitelist", {}).get("applied")),
        "cache_path": provenance.get("cache_path"),
    }


def aggregate_mapping(frame):
    counters = [c for c in frame if c.endswith("_n")]
    rows = []
    for (label, policy), group in frame.groupby(["label", "mapping_policy"], sort=False):
        row = {"label": label, "mapping_policy": policy, "tiles_n": len(group),
               "all_mapping_rejected_tiles_n": int(group.common_state.eq("no_mappable_candidates_after_failures").sum()),
               "legitimate_empty_native_tiles_n": int(group.common_state.eq("empty_native_prediction").sum()),
               "no_image_supported_tiles_n": int(group.common_state.eq("no_image_supported_candidates").sum())}
        row.update({key: int(group[key].sum()) if group[key].notna().all() else None for key in counters})
        row.update(image_support_rejection_rate_given_score_pass=ratio(row["image_support_rejected_n"], row["score_passed_n"]),
                   score_rejection_rate=ratio(row["score_rejected_n"], row["nonempty_native_instances_n"]),
                   pre_mapping_rejection_rate=ratio(row["pre_mapping_rejected_n"], row["nonempty_native_instances_n"]),
                   mapping_rejection_rate=ratio(row["mapping_rejected_n"], row["mapping_input_n"]),
                   dem_unusable_rate=ratio(row["dem_mapping_unusable_n"], row["mapping_input_n"]),
                   coherent_fallback_acceptance_rate_given_unusable=ratio(row["coherent_fallback_accepted_n"], row["dem_mapping_unusable_n"]),
                   window_suppression_rate=ratio(row["window_dedup_suppressed_n"], row["mapped_n"]),
                   possible_truncated_survivor_event_rate_given_suppression=ratio(row["possible_truncated_survivor_events_n"], row["window_dedup_suppressed_n"]))
        rows.append(row)
    return pd.DataFrame(rows)


def complete_primary_composite(frame):
    """Equal three-metric mean exists only when all three were measured.

    Stage maps may have area/object scores without boundary evaluation. Their
    missing BF1 is unavailable evidence, so never replace the preregistered
    three-metric mean with an apparent two-metric composite.
    """
    result = frame.copy()
    values = result.reindex(columns=METRICS).apply(pd.to_numeric, errors="coerce")
    measured = np.isfinite(values.to_numpy(float)).all(axis=1)
    result["primary_composite"] = np.nan
    result.loc[measured, "primary_composite"] = values.loc[measured].sum(axis=1) / len(METRICS)
    return result


def verify_finished_assembly(folder, expected_tiles, register):
    audit_path = next((path for path in (folder / "evaluation_metadata.json", folder / "evaluation_audit.json") if path.is_file()), folder / "evaluation_metadata.json")
    metrics_path = folder / "regional_metrics.csv"
    register(audit_path); register(metrics_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if (audit.get("status") != "pass" or audit.get("phase") != "development"
            or audit.get("incomplete_engineering_subset") is not False or not audit.get("finished_utc")
            or set(audit.get("selected_tiles", [])) != expected_tiles
            or set(audit.get("expected_phase_tiles", [])) != expected_tiles):
        raise ValueError(f"{folder}: finished complete 29-tile development assembly required")
    registry_path = folder / "common_registry.json"
    register(registry_path)
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    frame = pd.read_csv(metrics_path)
    primary = frame.loc[frame.truth.eq("T_auto")].copy()
    if len(primary) == 0 or not primary.region.eq("Brooklyn").all() or not primary.phase.eq("development").all() or not primary.input_tiles.eq(29).all():
        raise ValueError("Development metric phase/region/tile population inconsistent")
    if primary["incomplete_engineering_subset"].any() or primary.method.duplicated().any():
        raise ValueError("Partial or duplicated primary development routes")
    for _, row in primary.loc[primary.method.isin(PRIMARY_METHODS)].iterrows():
        for metric in METRICS:
            if metric not in row or not math.isfinite(float(row[metric])) or not 0 <= float(row[metric]) <= 1:
                raise ValueError(f"{row.method}: finite completed {metric} required")
    primary["source_assembly"] = str(folder)
    primary = complete_primary_composite(primary)
    completion_path = folder / "completion_metrics.csv"
    register(completion_path)
    completion = pd.read_csv(completion_path)
    primary = primary.merge(completion, on=["region", "method"], how="left", validate="one_to_one")
    denominators = audit["fixed_development_or_test_denominators"]["Brooklyn"]
    if not primary.n_missing_truth.eq(denominators["fixed_missing_n"]).all():
        raise ValueError("Fixed missing reference denominator differs among development routes")
    whitelist_path = folder / "native_candidate_whitelist.json"
    register(whitelist_path)
    membership = json.loads(whitelist_path.read_text(encoding="utf8"))["tiles"]
    descriptor = {"metrics_path": str(metrics_path), "metadata_path": str(audit_path),
                  "common_membership": membership, "selection_protocol": registry["selection_protocol"],
                  "fixed_denominators": denominators}
    return primary, descriptor


def compare_routes(frame):
    rows = []
    index = frame.set_index("method")
    for method in ("gamof_sam3_full", "osm_geometry_only_preserve_sam3"):
        for reference in ("sam3_native", "osm_plus_sam3_native", "M0"):
            a, b = index.loc[method], index.loc[reference]
            row = {"method": method, "reference": reference}
            row.update({metric + "_delta_pp": 100 * (float(a[metric]) - float(b[metric])) for metric in METRICS + ["primary_composite"]})
            row.update(n_matched_delta=int(a.n_matched) - int(b.n_matched),
                       n_fp_delta=int(a.n_fp) - int(b.n_fp), n_fn_delta=int(a.n_fn) - int(b.n_fn),
                       fixed_missing_recovered_delta=int(a.n_missing_recovered) - int(b.n_missing_recovered))
            rows.append(row)
    return pd.DataFrame(rows)


def exact_prediction_comparison(expected, observed):
    """Compare scientific identities and geometry directly; no file digests."""
    for frame in (expected, observed):
        if frame.building_id.astype(str).duplicated().any():
            raise ValueError('Repeated prediction identity')
    original = {str(r.building_id): (str(r.source), r.geometry.wkb_hex) for r in expected.itertuples()}
    current = {str(r.building_id): (str(r.source), r.geometry.wkb_hex) for r in observed.itertuples()}
    changed = sorted(uid for uid in original.keys() & current.keys() if original[uid] != current[uid])
    missing, added = sorted(original.keys() - current.keys()), sorted(current.keys() - original.keys())
    return {'status': 'pass' if not (changed or missing or added) else 'failed',
            'expected_n': len(expected), 'observed_n': len(observed), 'changed_ids': changed,
            'missing_ids': missing, 'added_ids': added,
            'row_order_equal': list(expected.building_id.astype(str)) == list(observed.building_id.astype(str))}


def timing_replay_configuration(v2_root, plan, tile):
    """Remove only registration reuse from the measured selected development route."""
    from Code.experiments.sam3_backbone.development_v2 import completed_job_folder, job_configuration
    v2_root = Path(v2_root).resolve()
    if tile not in plan['tiles']:
        raise ValueError('Timing replay cannot execute a tile outside the 29 development tiles')
    selection = json.loads((v2_root / 'evaluation/selection.json').read_text(encoding='utf8'))
    method = selection.get('selected_configuration')
    if selection.get('status') != 'pass' or method not in plan['candidate_configurations']:
        raise ValueError('A completed consensus-enabled development selection is required')
    original = completed_job_folder(v2_root, 'full', method, tile)
    if original is None:
        raise ValueError(f'Missing successful selected source for {tile}')
    config = job_configuration(plan, v2_root, 'full', method, tile)
    previous = json.loads((original / 'configuration.json').read_text(encoding='utf8'))
    for value in (config, previous):
        value['experiment'].pop('registration_reuse', None)
    if config != previous:
        raise ValueError('Timing replay scientific configuration differs beyond removal of registration reuse')
    if not config['alignment']['use_consensus'] or not config['experiment']['save_intermediates']:
        raise ValueError('Replay must retain consensus and the original intermediate/diagnostic settings')
    return config, original


def timing_replay_job(v2_root, output, tile):
    import geopandas as gpd
    from Code.pipeline import run
    from Code.experiments.sam3_backbone.development_v2 import load_protocol
    v2_root, output = Path(v2_root).resolve(), Path(output).resolve()
    plan, _ = load_protocol(v2_root / 'inputs/protocol.json')
    config, original = timing_replay_configuration(v2_root, plan, tile)
    folder = output / 'timing_replay' / tile
    require_output_path(folder, inputs=[v2_root], allow_existing=False)
    folder.mkdir(parents=True)
    write_json(folder / 'configuration.json', config)
    write_json(folder / 'status.json', {'status': 'running', 'tile': tile, 'phase': 'development'})
    try:
        run(config, folder / 'pipeline')
        expected = gpd.read_file(original / 'pipeline/buildings.gpkg')
        observed = gpd.read_file(folder / 'pipeline/buildings.gpkg')
        comparison = exact_prediction_comparison(expected, observed)
        comparison.update(tile=tile, source_pipeline=str(original / 'pipeline'),
                          replay_pipeline=str(folder / 'pipeline'), phase='development',
                          neural_inference=False, registration_reused=False)
        write_json(folder / 'comparison.json', comparison)
        if comparison['status'] != 'pass':
            raise RuntimeError(f'{tile}: timing replay changed scientific predictions; inspect comparison.json')
        write_json(folder / 'status.json', {'status': 'pass', 'tile': tile, 'phase': 'development',
                                           'predictions_equal': True})
    except Exception as error:
        write_json(folder / 'status.json', {'status': 'failed', 'tile': tile, 'error': repr(error)})
        raise


def timing_replay(v2_root, output, workers=12):
    """Measure all 29 full-prior development tiles without registration reuse."""
    import os
    import subprocess
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from Code.experiments.sam3_backbone.development_v2 import load_protocol
    v2_root, output = Path(v2_root).resolve(), Path(output).resolve()
    plan, _ = load_protocol(v2_root / 'inputs/protocol.json')
    if not 1 <= workers <= 12:
        raise ValueError('Timing replay permits 1 to 12 tile subprocesses')
    destination = output / 'timing_replay'
    require_output_path(destination, inputs=[v2_root], allow_existing=False)
    # Validate every scientific configuration before starting any tile.
    for tile in plan['tiles']:
        timing_replay_configuration(v2_root, plan, tile)
    destination.mkdir(parents=True)
    started = time.monotonic()
    state = {'status': 'running', 'phase': 'development', 'tiles': plan['tiles'], 'workers': workers,
             'started_utc': datetime.now(timezone.utc).isoformat(), 'neural_inference': False,
             'registration_reuse': False, 'completed_tiles': [], 'errors': []}
    write_json(destination / 'execution_metadata.json', state)
    def launch(tile):
        environment = os.environ | {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
            'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
        result = subprocess.run([sys.executable, '-B', '-m', 'Code.experiments.sam3_backbone.summarize_development',
            '--version-root', str(v2_root), '--output', str(output), '--timing-job', tile],
            cwd=ROOT, env=environment, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr[-3500:])
        return tile
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(launch, tile): tile for tile in plan['tiles']}
        for future in as_completed(futures):
            try:
                state['completed_tiles'].append(future.result())
            except Exception as error:
                state['errors'].append({'tile': futures[future], 'error': repr(error)})
            state['wall_seconds'] = time.monotonic() - started
            write_json(destination / 'execution_metadata.json', state)
            print(f'TIMING {len(state["completed_tiles"])}/29 complete, {len(state["errors"])} failed', flush=True)
    state.update(status='failed' if state['errors'] else 'pass',
                 finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic() - started)
    write_json(destination / 'execution_metadata.json', state)
    if state['errors']:
        raise RuntimeError('Timing replay failed; preserve outputs and inspect without tuning')


def compare_development_versions(v2_root, legacy_root, output, workers=3):
    """Freshly score saved old/new development vectors on the same P0/ROI/truth."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import geopandas as gpd
    from Code.evaluation import prepare
    from Code.geometry import validate_buildings
    from Code.metrics import area_metrics
    from Code.experiments.sam3_backbone.development_v2 import load_protocol
    from Code.experiments.sam3_backbone.assemble_native_regions import import_local
    v2_root, legacy_root = Path(v2_root).resolve(), Path(legacy_root).resolve()
    output = require_output_path(output, inputs=[v2_root, legacy_root])
    plan, metadata = load_protocol(v2_root / 'inputs/protocol.json')
    if workers < 1 or workers > 4:
        raise ValueError('Use 1 to 4 read-only evaluation workers')
    selected = json.loads((v2_root / 'evaluation/selection.json').read_text(encoding='utf8'))
    if selected['status'] != 'pass':
        raise ValueError('A completed development selection is required')
    prior = gpd.read_file(v2_root / 'inputs/full/prior.gpkg')
    native = gpd.read_file(v2_root / 'inputs/common_native.gpkg').to_crs(prior.crs)
    roi_frame = gpd.read_file(v2_root / 'inputs/evaluation_roi.gpkg').to_crs(prior.crs)
    truth_path = ROOT / 'results/study_20260929/truth/Brooklyn/truth.gpkg'
    truth = prepare(gpd.read_file(truth_path, layer='T_auto'), str(prior.crs), 'building_id')
    fusion = import_local('development_supplement_fusion', ROOT / 'Paper/scripts/evaluate_fusion_controls_20261007.py')
    def identities(frame):
        return {str(r.building_id): r.geometry.wkb_hex for r in frame.itertuples()}
    prior_ids, native_ids = set(prior.building_id.astype(str)), set(native.building_id.astype(str))
    original_geometry = identities(prior) | identities(native)
    contracts, selections, config_records, cases, transitions = [], [], [], [], []
    def subset(frame, case):
        frame = frame.to_crs(prior.crs).copy()
        validate_buildings(frame)
        osm = frame.source.eq('OSM') & frame.building_id.astype(str).isin(prior_ids)
        dl = frame.source.eq('DL') & frame.building_id.astype(str).isin(native_ids)
        selections.append({'case': case, 'input_n': len(frame), 'retained_n': int((osm | dl).sum()),
                           'excluded_n': int((~(osm | dl)).sum()),
                           'selection': 'Original P0 OSM IDs; original shared native registry membership/owner; never updated geometry'})
        return frame.loc[osm | dl].copy()
    def add_case(route, stage, path, frame=None, populations=('all', 'OSM', 'DL')):
        case = route + '__' + stage
        frame = subset(gpd.read_file(path) if frame is None else frame, case)
        cases.append((case, route, stage, str(path), frame, populations))
        return frame
    add_case('control', 'Raw_OSM', v2_root / 'inputs/full/prior.gpkg')
    add_case('control', 'SAM3', v2_root / 'inputs/common_native.gpkg')
    add_case('control', 'append_global', v2_root / 'inputs/full/append.gpkg')
    add_case('control', 'append_old_context', legacy_root / 'development_context_matched_append_v1/regional/Brooklyn/osm_sam3_context_matched_append.gpkg')
    for method in ('guarded', selected['selected_configuration']):
        add_case('new_' + method, 'final', v2_root / f'assembled/full/{method}.gpkg')
    for variant, run_name, prefix in [('full', 'development_full_v1', 'gamof_sam3'),
                                      ('osm_only', 'development_osm_only_v1', 'osm_geometry_only_preserve_sam3'),
                                      ('no_consensus', 'development_no_consensus_v1', 'gamof_sam3')]:
        route = 'old_' + variant
        regional = legacy_root / f'development_evaluation_{variant}_v1/regional/Brooklyn'
        old_prior = gpd.read_file(regional / 'original_selected_prior.gpkg').to_crs(prior.crs)
        old_native = gpd.read_file(regional / 'common_native.gpkg').to_crs(prior.crs)
        old_roi = gpd.read_file(regional / 'evaluation_roi.gpkg').to_crs(prior.crs)
        contract = {'route': route, 'prior_n': len(old_prior), 'native_n': len(old_native),
                    'prior_ids_and_wkb_equal': identities(old_prior) == identities(prior),
                    'native_ids_and_wkb_equal': identities(old_native) == identities(native),
                    'roi_symmetric_difference_m2': float(old_roi.geometry.union_all().symmetric_difference(roi_frame.geometry.union_all()).area),
                    'mapping_policy': plan['mapping_policy'], 'tiles_n': 29}
        if not contract['prior_ids_and_wkb_equal'] or not contract['native_ids_and_wkb_equal'] or contract['roi_symmetric_difference_m2'] > 1e-5:
            raise ValueError(f'{route}: scientific input populations differ')
        contracts.append(contract)
        quality_frames = []
        for row in metadata.itertuples():
            tile_root = legacy_root / run_name / row.tile_id
            config = json.loads((tile_root / 'configuration.json').read_text(encoding='utf8'))
            old_context = gpd.read_file(ROOT / 'Dataset' / row.dataset_path / 'osm.gpkg')
            context = gpd.read_file(ROOT / 'Dataset' / row.dataset_path / 'processing_extent.gpkg').to_crs(prior.crs).geometry.union_all()
            config_records.append({'route': route, 'tile': row.tile_id,
                'old_context_osm_n': len(old_context), 'old_context_outside_P0_n': int((~old_context.building_id.astype(str).isin(prior_ids)).sum()),
                'new_same_P0_context_n': int(prior.geometry.intersects(context).sum()),
                'consensus': config['alignment']['use_consensus'],
                'native_registration': not config['alignment'].get('geometry_update_existing_only', False),
                'native_screening': config['dl']['quality_filter'].get('screening_enabled', True),
                'native_smoothing': config['dl']['quality_filter'].get('smoothing_enabled', True),
                'acm_regularization_all_sources': config['acm'].get('regularization_enabled', True),
                'osm_regularization_enabled': config['acm'].get('regularization_enabled', True),
                'new_osm_regularization_enabled': False,
                'mapping_policy': config['dl']['native_mapping_policy'],
                'cache_tile_id': Path(config['dl']['native_cache']).parent.name})
            quality_frames.append(gpd.read_file(tile_root / 'gamof_sam3_tile/native_candidates_filtered.gpkg').to_crs(prior.crs))
        quality = gpd.GeoDataFrame(pd.concat(quality_frames, ignore_index=True), geometry='geometry', crs=prior.crs)
        add_case(route, 'quality_before_fusion', legacy_root / run_name, frame=quality, populations=('DL',))
        stages = [('completed', prefix + '_stage_completed.gpkg'), ('registered', prefix + '_stage_registered.gpkg'),
                  ('refined', prefix + '_stage_refined.gpkg')]
        if variant != 'osm_only':
            stages += [('precleanup', 'gamof_sam3_precleanup.gpkg'), ('spur', 'gamof_sam3_no_branch.gpkg'),
                       ('final_branch', 'gamof_sam3_full.gpkg')]
        else:
            stages += [('final', 'osm_geometry_only_preserve_sam3.gpkg')]
        for stage, filename in stages:
            add_case(route, stage, regional / filename)
    # Source-preserving stage transitions quantify membership and geometry
    # changes; they do not claim an isolated causal regularization effect.
    for route in sorted({item[1] for item in cases if item[1].startswith('old_')}):
        previous = {'OSM': ('Raw_OSM', prior), 'DL': ('raw_mapped_native', native)}
        for case, version, stage, path, frame, populations in cases:
            if version != route:
                continue
            for source in ('OSM', 'DL'):
                if stage == 'quality_before_fusion' and source == 'OSM':
                    continue
                before_stage, before = previous[source]
                before = before.loc[before.source.eq(source)]
                after = frame.loc[frame.source.eq(source)]
                a, b = identities(before), identities(after)
                transitions.append({'route': route, 'source': source, 'before_stage': before_stage, 'after_stage': stage,
                    'before_n': len(a), 'after_n': len(b), 'dropped_n': len(a.keys() - b.keys()),
                    'added_n': len(b.keys() - a.keys()), 'retained_n': len(a.keys() & b.keys()),
                    'changed_geometry_n': sum(a[uid] != b[uid] for uid in a.keys() & b.keys())})
                previous[source] = (stage, after)
    output.mkdir(parents=True)
    write_json(output / 'analysis_metadata.json', {'status': 'running', 'phase': 'development', 'tiles': plan['tiles'],
        'reference': str(truth_path), 'reference_layer': 'T_auto', 'prior': str(v2_root / 'inputs/full/prior.gpkg'),
        'roi': str(v2_root / 'inputs/evaluation_roi.gpkg'), 'model_inference': False, 'parameters_changed': False})
    pd.DataFrame(contracts).to_csv(output / 'input_contracts.csv', index=False)
    pd.DataFrame(config_records).to_csv(output / 'processing_context_and_switches.csv', index=False)
    pd.DataFrame(selections).to_csv(output / 'owner_selection.csv', index=False)
    pd.DataFrame(transitions).to_csv(output / 'source_stage_transitions.csv', index=False)
    truth_samples = fusion.boundary.samples(fusion.formal(truth, roi_frame.geometry.union_all()))
    def evaluate(item):
        case, route, stage, path, frame, populations = item
        result = []
        for population in populations:
            current = frame if population == 'all' else frame.loc[frame.source.eq(population)].copy()
            folder = output / 'cases' / case / population
            folder.mkdir(parents=True)
            prepared = prepare(current, str(prior.crs), 'building_id')
            record, instances, boundaries, _, _ = fusion.score(prepared, truth, roi_frame, region='Brooklyn',
                method=case, truth_samples=truth_samples, with_boundaries=True, compute_geometry=False,
                fresh_area=area_metrics(current, truth, crs=str(prior.crs), coverage=roi_frame, _prepared=True))
            record.update(case=case, route=route, stage=stage, population=population, prediction_path=path,
                          selected_population_n=len(current), phase='development', input_tiles=29,
                          changed_from_original_geometry_n=sum(r.geometry.wkb_hex != original_geometry[str(r.building_id)] for r in current.itertuples()),
                          area_protocol_version='area_union_v2_roi_clip_first', area_operation_order=AREA_OPERATION)
            for boundary_record in boundaries:
                boundary_record['area_operation_order'] = AREA_OPERATION
            if population == 'all':
                for source in ('OSM', 'DL'):
                    for status in ('TP', 'FP'):
                        record[source.lower() + '_' + status.lower() + '_in_joint_matching_n'] = int((instances.prediction_source.eq(source) & instances.object_status.eq(status)).sum())
            instances.to_csv(folder / 'instances.csv', index=False)
            pd.DataFrame(boundaries).to_csv(folder / 'boundary_tolerances.csv', index=False)
            write_json(folder / 'metrics.json', record)
            result.append(record)
        print(f'COMPARED {case}', flush=True)
        return result
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(evaluate, case) for case in cases]):
            records.extend(future.result())
    table = pd.DataFrame(records).sort_values(['route', 'case', 'population'])
    table.to_csv(output / 'metrics.csv', index=False)
    events, regularization = legacy_event_tables(v2_root, legacy_root)
    events.to_csv(output / 'source_event_reasons.csv', index=False)
    regularization.to_csv(output / 'osm_dl_regularization_observations.csv', index=False)
    details = legacy_stage_evidence(v2_root, legacy_root, output)
    for filename, frame in details.items():
        frame.to_csv(output / filename, index=False)
    write_json(output / 'analysis_metadata.json', {'status': 'pass', 'phase': 'development', 'tiles': plan['tiles'],
        'cases_n': len(cases), 'metric_rows': len(table), 'reference_n': int(table.n_gt.iloc[0]),
        'reference': str(truth_path), 'reference_layer': 'T_auto', 'prior': str(v2_root / 'inputs/full/prior.gpkg'),
        'roi': str(v2_root / 'inputs/evaluation_roi.gpkg'), 'metric_source': 'fresh saved-vector evaluation, no old metric rows used',
        'selected_configuration': selected['selected_configuration'], 'model_inference': False, 'parameters_changed': False,
        'source_population_interpretation': 'OSM-only and DL-only F1 use the entire same reference; they are not additive. Joint TP/FP source counts use all-population matching.',
        'regularization_limit': 'Old registered-to-refined changes include contour deformation and OSM/DL regularization together; no saved pre-regularization ACM geometry exists for isolated attribution.',
        'new_regularization_scope': 'The new global regularization_enabled=False disables both OSM and DL regularization, not only SAM3 smoothing.',
        'stage_interpretation': 'Observed stage transitions are associative, not isolated causal effects.',
        'area_operation_order': AREA_OPERATION,
        'finished_utc': datetime.now(timezone.utc).isoformat()})
    return table


def legacy_event_tables(v2_root, legacy_root):
    """Recount original-owner/source-tile diagnostics without historical totals."""
    import geopandas as gpd
    from Code.experiments.sam3_backbone.development_v2 import load_protocol
    v2_root, legacy_root = Path(v2_root), Path(legacy_root)
    plan, _ = load_protocol(v2_root / 'inputs/protocol.json')
    prior = gpd.read_file(v2_root / 'inputs/full/prior.gpkg')
    native = gpd.read_file(v2_root / 'inputs/common_native.gpkg')
    source_tiles = dict(zip(prior.building_id.astype(str), prior.owner_tile_id.astype(str)))
    source_tiles.update(dict(zip(native.building_id.astype(str), native.source_tile.astype(str))))
    sources = {uid: 'OSM' for uid in prior.building_id.astype(str)} | {uid: 'DL' for uid in native.building_id.astype(str)}
    events, regularization = [], []
    for variant, run in [('full', 'development_full_v1'), ('osm_only', 'development_osm_only_v1'),
                         ('no_consensus', 'development_no_consensus_v1')]:
        route = 'old_' + variant
        for tile in plan['tiles']:
            path = legacy_root / run / tile / 'gamof_sam3_tile/diagnostics.csv'
            frame = pd.read_csv(path, usecols=lambda key: key in {'building_id', 'candidate_uid', 'stage', 'reason'}, low_memory=False)
            ids = frame.building_id.where(frame.building_id.notna(), frame.get('candidate_uid')).astype(str)
            frame = frame.loc[ids.map(source_tiles).eq(tile)].copy()
            frame['building_id'] = ids.loc[frame.index]
            frame['source'] = frame.building_id.map(sources)
            frame['route'] = route
            events.append(frame[['route', 'building_id', 'source', 'stage', 'reason']])
        prefix = 'osm_geometry_only_preserve_sam3' if variant == 'osm_only' else 'gamof_sam3'
        region = legacy_root / f'development_evaluation_{variant}_v1/regional/Brooklyn'
        registered = gpd.read_file(region / (prefix + '_stage_registered.gpkg')).set_index('building_id')
        refined = gpd.read_file(region / (prefix + '_stage_refined.gpkg'))
        for row in refined.itertuples():
            uid = str(row.building_id)
            if uid not in sources or uid not in registered.index:
                continue
            regularization.append({'route': route, 'building_id': uid, 'source': sources[uid],
                'regularization_status': getattr(row, 'regularization_status', None),
                'refinement_status': getattr(row, 'refinement_status', None),
                'registered_to_refined_geometry_changed': row.geometry.wkb_hex != registered.loc[uid].geometry.wkb_hex,
                'interpretation': 'Joint ACM/regularization observation; applied can label a proposal later rolled back'})
    events = pd.concat(events, ignore_index=True)
    summary = events.groupby(['route', 'source', 'stage', 'reason'], dropna=False).agg(
        events_n=('building_id', 'size'), unique_objects_n=('building_id', 'nunique')).reset_index()
    return summary, pd.DataFrame(regularization)


def dropped_identity_records(before, after, matching, roi):
    """Classify removed stored identities by the preceding fixed matching.

    A removed TP is an identity-level observation, not automatically a lost
    reference: another prediction may match that reference at the next stage.
    """
    ids_after = set(after.building_id.astype(str))
    matches = matching.loc[matching.prediction_id.notna()].copy()
    matches['prediction_id'] = matches.prediction_id.astype(str)
    if matches.prediction_id.duplicated().any():
        raise ValueError('One preceding matching record per prediction is required')
    matches = matches.set_index('prediction_id')
    records = []
    for row in before.itertuples():
        uid = str(row.building_id)
        if uid in ids_after:
            continue
        inside = bool(row.geometry.representative_point().covered_by(roi))
        record = {'building_id': uid, 'source': row.source, 'before_inside_roi': inside,
                  'before_object_status': 'outside_ROI' if not inside else 'not_in_formal_unique_matching',
                  'before_gt_id': None, 'before_match_iou': None}
        if uid in matches.index:
            matched = matches.loc[uid]
            record.update(before_object_status=matched.object_status,
                          before_gt_id=matched.gt_id, before_match_iou=matched.match_iou)
        records.append(record)
    return records


def legacy_stage_evidence(v2_root, legacy_root, comparison_root):
    """Describe saved-stage changes without rerunning or causal attribution."""
    import geopandas as gpd
    from Code.experiments.sam3_backbone.development_v2 import load_protocol
    v2_root, legacy_root, comparison_root = map(Path, (v2_root, legacy_root, comparison_root))
    plan, _ = load_protocol(v2_root / 'inputs/protocol.json')
    prior = gpd.read_file(v2_root / 'inputs/full/prior.gpkg')
    native = gpd.read_file(v2_root / 'inputs/common_native.gpkg').to_crs(prior.crs)
    roi = gpd.read_file(v2_root / 'inputs/evaluation_roi.gpkg').to_crs(prior.crs).geometry.union_all()
    source_tiles = dict(zip(prior.building_id.astype(str), prior.owner_tile_id.astype(str)))
    source_tiles.update(dict(zip(native.building_id.astype(str), native.source_tile.astype(str))))
    valid_ids = set(source_tiles)
    metrics = pd.read_csv(comparison_root / 'metrics.csv')
    drops, deltas, config_differences, config_checks, geometry_comparisons = [], [], [], [], []
    frames = {}
    def load_frame(path):
        frame = gpd.read_file(path).to_crs(prior.crs)
        return frame.loc[frame.building_id.astype(str).isin(valid_ids)].copy()
    def read_matches(case):
        return pd.read_csv(comparison_root / 'cases' / case / 'all/instances.csv')
    for variant, run in [('full', 'development_full_v1'), ('osm_only', 'development_osm_only_v1'),
                         ('no_consensus', 'development_no_consensus_v1')]:
        route = 'old_' + variant
        events = []
        for tile in plan['tiles']:
            frame = pd.read_csv(legacy_root / run / tile / 'gamof_sam3_tile/diagnostics.csv',
                usecols=lambda key: key in {'building_id', 'candidate_uid', 'stage', 'reason'}, low_memory=False)
            ids = frame.building_id.where(frame.building_id.notna(), frame.get('candidate_uid')).astype(str)
            frame = frame.loc[ids.map(source_tiles).eq(tile)].copy()
            frame['building_id'] = ids.loc[frame.index]
            events.append(frame)
        events = pd.concat(events, ignore_index=True)
        event_reasons = events.assign(event=events.stage.astype(str) + ':' + events.reason.astype(str)).groupby(
            'building_id').event.agg(lambda values: '|'.join(sorted(set(values))))
        stages = ['completed', 'registered', 'refined']
        stages += ['final'] if variant == 'osm_only' else ['precleanup', 'spur', 'final_branch']
        previous = {'OSM': ('Raw_OSM', prior, read_matches('control__Raw_OSM')),
                    'DL': ('raw_mapped_native', native, read_matches('control__SAM3'))}
        quality_parts = [gpd.read_file(legacy_root / run / tile / 'gamof_sam3_tile/native_candidates_filtered.gpkg').to_crs(prior.crs)
                         for tile in plan['tiles']]
        quality = gpd.GeoDataFrame(pd.concat(quality_parts, ignore_index=True), geometry='geometry', crs=prior.crs)
        quality = quality.loc[quality.building_id.astype(str).isin(valid_ids)].copy()
        for stage in ['quality_before_fusion', *stages]:
            if stage == 'quality_before_fusion':
                current, matching = quality, None
            else:
                metric = metrics.loc[metrics.route.eq(route) & metrics.stage.eq(stage) & metrics.population.eq('all')].iloc[0]
                current, matching = load_frame(metric.prediction_path), read_matches(route + '__' + stage)
                frames[(route, stage)] = current
            for source in ('OSM', 'DL'):
                if stage == 'quality_before_fusion' and source == 'OSM':
                    continue
                before_stage, before, before_matches = previous[source]
                after = current.loc[current.source.eq(source)]
                for item in dropped_identity_records(before.loc[before.source.eq(source)], after, before_matches, roi):
                    item.update(route=route, before_stage=before_stage, after_stage=stage,
                        source_tile=source_tiles[item['building_id']],
                        original_owner_events=event_reasons.get(item['building_id'], ''),
                        before_matching_population='raw SAM3 only' if before_stage == 'raw_mapped_native' else 'joint OSM/DL')
                    drops.append(item)
                previous[source] = (stage, after, matching if matching is not None else pd.read_csv(
                    comparison_root / 'cases' / (route + '__quality_before_fusion') / 'DL/instances.csv'))
        for population in ('all', 'OSM', 'DL'):
            rows = metrics.loc[metrics.route.eq(route) & metrics.population.eq(population)].set_index('stage')
            for before_stage, after_stage in zip(stages[:-1], stages[1:]):
                a, b = rows.loc[before_stage], rows.loc[after_stage]
                item = {'route': route, 'population': population, 'before_stage': before_stage, 'after_stage': after_stage,
                        'before_stored_n': int(a.selected_population_n), 'after_stored_n': int(b.selected_population_n),
                        'matched_delta': int(b.n_matched - a.n_matched), 'fp_delta': int(b.n_fp - a.n_fp)}
                item.update({key + '_delta_pp': float((b[key] - a[key]) * 100) for key in METRICS})
                deltas.append(item)
    def flatten(value, prefix=''):
        result = {}
        for key, item in value.items():
            name = prefix + '.' + key if prefix else key
            if isinstance(item, dict):
                result.update(flatten(item, name))
            else:
                result[name] = item
        return result
    for tile in plan['tiles']:
        a = flatten(json.loads((legacy_root / 'development_full_v1' / tile / 'configuration.json').read_text(encoding='utf8')))
        b = flatten(json.loads((legacy_root / 'development_no_consensus_v1' / tile / 'configuration.json').read_text(encoding='utf8')))
        changed = [key for key in a.keys() | b.keys() if a.get(key) != b.get(key)]
        config_checks.append({'tile': tile, 'only_consensus_and_variant_label_differ':
            set(changed) == {'alignment.use_consensus', 'experiment.mechanism_variant'}, 'difference_keys': '|'.join(sorted(changed))})
        config_differences.extend({'tile': tile, 'key': key, 'full': json.dumps(a.get(key)),
                                  'no_consensus': json.dumps(b.get(key))} for key in sorted(changed))
    for stage in ('completed', 'registered', 'refined', 'final_branch'):
        a, b = frames[('old_full', stage)], frames[('old_no_consensus', stage)]
        for source in ('OSM', 'DL'):
            left = a.loc[a.source.eq(source)].set_index('building_id')
            right = b.loc[b.source.eq(source)].set_index('building_id')
            shared = sorted(left.index.intersection(right.index))
            changed = [uid for uid in shared if left.loc[uid].geometry.wkb_hex != right.loc[uid].geometry.wkb_hex]
            distances = [left.loc[uid].geometry.centroid.distance(right.loc[uid].geometry.centroid) for uid in changed]
            ious = [left.loc[uid].geometry.intersection(right.loc[uid].geometry).area /
                    left.loc[uid].geometry.union(right.loc[uid].geometry).area for uid in changed]
            geometry_comparisons.append({'before_route': 'old_full', 'after_route': 'old_no_consensus',
                'stage': stage, 'source': source, 'shared_ids_n': len(shared), 'changed_geometry_n': len(changed),
                'only_full_n': len(left.index.difference(right.index)), 'only_no_consensus_n': len(right.index.difference(left.index)),
                'changed_centroid_distance_m_mean': float(np.mean(distances)) if distances else 0.,
                'changed_centroid_distance_m_median': float(np.median(distances)) if distances else 0.,
                'changed_centroid_distance_m_max': float(np.max(distances)) if distances else 0.,
                'changed_pair_iou_mean': float(np.mean(ious)) if ious else 1.,
                'changed_pair_iou_median': float(np.median(ious)) if ious else 1.})
    return {'dropped_identity_outcomes.csv': pd.DataFrame(drops), 'stage_metric_deltas.csv': pd.DataFrame(deltas),
            'old_consensus_configuration_differences.csv': pd.DataFrame(config_differences),
            'old_consensus_configuration_checks.csv': pd.DataFrame(config_checks),
            'old_consensus_common_geometry.csv': pd.DataFrame(geometry_comparisons)}


def runtime_tables(observations):
    """Keep measured pipeline time, composed reuse cost and batch wall distinct."""
    records = []
    for raw in observations['rows']:
        row = {key: value for key, value in raw.items() if key != 'stages'}
        row.update({'stage_' + key + '_s': value for key, value in raw['stages'].items()})
        if not math.isfinite(float(row['pipeline_runtime_s'])) or row['pipeline_runtime_s'] < 0:
            raise ValueError('Measured nonnegative runtime is required')
        composed = (row['pipeline_runtime_s'] - row['registered_s'] + row['parent_registered_s']
                    if row['registration_reused'] else row['pipeline_runtime_s'])
        if not math.isfinite(composed) or not np.isclose(composed, row['composed_no_reuse_cost_s'], rtol=0, atol=1e-12):
            raise ValueError('Composed cost must equal measured child minus reuse stage plus measured parent stage')
        records.append(row)
    frame = pd.DataFrame(records)
    keys = ['category', 'scenario', 'method', 'tile']
    if frame.duplicated(keys).any():
        raise ValueError('Repeated runtime observation')
    summaries = []
    for values, group in frame.groupby(keys[:3], sort=False):
        row = dict(zip(keys[:3], values))
        row.update(tiles_n=len(group), reused_tiles_n=int(group.registration_reused.sum()))
        for field in ('pipeline_runtime_s', 'registered_s', 'parent_registered_s', 'composed_no_reuse_cost_s', 'stage_sum_s'):
            samples = pd.to_numeric(group[field], errors='coerce').dropna()
            row[field + '_observed_n'] = len(samples)
            for stat in ('mean', 'median', 'min', 'max', 'sum'):
                row[field + '_' + stat] = float(getattr(samples, stat)()) if len(samples) else np.nan
        timestamps = pd.to_datetime(group.finished_utc, utc=True) - pd.to_datetime(group.started_utc, utc=True).min()
        row['observed_timestamp_envelope_s'] = float(timestamps.max().total_seconds())
        row['batch_wall_s'] = (observations['timing_replay_execution']['wall_seconds']
                               if values[0] == 'no_reuse_timing_replay' else np.nan)
        summaries.append(row)
    return frame, pd.DataFrame(summaries)


def summarize_runtime(observations, output):
    """Summarize observed 464 original and 29 non-reused development pipelines."""
    if isinstance(observations, (str, Path)):
        observations = json.loads(Path(observations).read_text(encoding='utf-8-sig'))
    expected = set(pd.read_csv(ROOT / 'Dataset/metadata.csv').loc[lambda f: f.split.eq('brooklyn_dev'), 'tile_id'])
    if (observations.get('status') != 'pass' or observations.get('phase') != 'development'
        or set(observations['tiles']) != expected or len(expected) != 29
        or observations['timing_replay_execution']['status'] != 'pass'):
        raise ValueError('Only a completed 29-tile development timing replay can be summarized')
    frame, summary = runtime_tables(observations)
    counts = frame.category.value_counts().to_dict()
    if counts != {'original_execution': 464, 'no_reuse_timing_replay': 29} or not set(frame.tile) <= expected:
        raise ValueError('Timing population differs from the observed development execution')
    output = require_output_path(output, allow_existing=True)
    if (output / 'runtime_metadata.json').exists():
        raise FileExistsError('Completed runtime analysis is read-only')
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / 'per_tile_runtime.csv', index=False)
    summary.to_csv(output / 'runtime_summary.csv', index=False)
    stage_columns = [column for column in frame if column.startswith('stage_') and column != 'stage_sum_s']
    selected = frame.loc[frame.category.eq('no_reuse_timing_replay')]
    selected[['tile', 'pipeline_runtime_s', 'observed_timestamp_interval_s', *stage_columns,
              'stage_sum_s', 'run_file', 'runtime_file']].to_csv(output / 'selected_full_no_reuse_per_tile.csv', index=False)
    write_json(output / 'runtime_metadata.json', {'status': 'pass', 'phase': 'development', 'tiles': sorted(expected),
        'original_jobs_n': 464, 'measured_no_reuse_jobs_n': 29, 'neural_inference_included': False,
        'prediction_comparison': 'All 29 replay outputs equal original selected outputs by UID, source and exact WKB.',
        'actual_pipeline_time': 'run.json runtime_seconds; timestamps separately describe the recorded interval. This excludes Python startup before the pipeline tracker.',
        'composed_cost': 'Original child runtime minus its measured registered stage plus its measured parent registered stage. This is a composed estimate, not a measured standalone execution.',
        'stage_sum': 'Sum of stage wall durations, not CPU time. It excludes untimed pipeline work such as report/export overhead.',
        'batch_wall': 'Only timing_replay/execution_metadata.json supplies measured batch wall; other groups have a timestamp envelope, which can contain gaps and retries.',
        'scope': 'Cached-native tile geometry pipeline including its original diagnostics/intermediates; excludes SAM3 neural inference, regional assembly and reference evaluation.',
        'timing_replay_execution': observations['timing_replay_execution'],
        'finished_utc': datetime.now(timezone.utc).isoformat()})
    return frame, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "Dataset")
    parser.add_argument("--assembled", nargs="+", type=Path)
    parser.add_argument("--mapping", action="append", default=[], metavar="LABEL=ROOT")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument('--version-root', type=Path)
    parser.add_argument('--timing-replay', action='store_true')
    parser.add_argument('--timing-job')
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    if args.timing_replay or args.timing_job:
        if args.version_root is None or (args.timing_replay and args.timing_job):
            raise ValueError('Use one timing mode and an explicit completed development root')
        if args.timing_job:
            return timing_replay_job(args.version_root, args.output, args.timing_job)
        return timing_replay(args.version_root, args.output, args.workers)
    if not args.assembled and not args.mapping:
        raise ValueError("At least one finished assembly or complete mapping root is required")
    output = args.output.resolve()
    mapping_roots = []
    for specification in args.mapping:
        if "=" not in specification:
            raise ValueError("Mapping descriptor must be LABEL=ROOT")
        mapping_roots.append(Path(specification.split("=", 1)[1]))
    output = require_output_path(output, inputs=[*(args.assembled or []), *mapping_roots, args.dataset_root], allow_existing=False)
    if (output / "summary_metadata.json").exists() or (output / "summary_audit.json").exists():
        raise ValueError("Summary version already exists; choose a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    inputs = []
    def register(path):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        value = str(path)
        if value not in inputs:
            inputs.append(value)
        return value
    metadata_path = args.dataset_root.resolve() / "metadata.csv"
    register(metadata_path); register(Path(__file__))
    metadata = pd.read_csv(metadata_path)
    dev = metadata.loc[metadata.split.eq("brooklyn_dev")].copy()
    expected_tiles = set(dev.tile_id.astype(str))
    if len(expected_tiles) != 29 or not dev.region.eq("Brooklyn").all():
        raise ValueError("Dataset must declare the unchanged 29 Brooklyn development tiles")
    tile_mapping, mapping_events, descriptors = [], [], []
    for specification in args.mapping:
        if "=" not in specification:
            raise ValueError("Mapping descriptor must be LABEL=ROOT")
        label, raw_folder = specification.split("=", 1)
        folder = Path(raw_folder).resolve()
        policies, models = set(), []
        for tile in sorted(expected_tiles):
            provenance_path = folder / tile / "common/native_candidate_provenance.json"
            state_path = folder / tile / "status.json"
            register(provenance_path); register(state_path)
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("state") not in {"interface_complete", "tile_development_complete"}:
                raise ValueError(f"{tile}: mapping input incomplete/failed")
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            audit_path = provenance_path.parent / "native_candidate_audit.jsonl"
            register(audit_path)
            events = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line]
            support_counts = Counter(event["reason"] for event in events if event.get("stage") == "native_support")
            record = mapping_record(provenance, tile_id=tile, label=label, support_counts=support_counts)
            policies.add(record["mapping_policy"])
            models.append({key: value for key, value in provenance["model"].items() if not key.endswith("sha256")})
            tile_mapping.append(record)
            for event in events:
                if event.get("stage") in {"native_support", "native_rpc", "native_window_dedup", "native_candidate_whitelist"}:
                    mapping_events.append({"label": label, "tile_id": tile, "mapping_policy": record["mapping_policy"],
                                           "candidate_uid": event.get("candidate_uid"), "stage": event["stage"], "reason": event["reason"],
                                           "possible_truncated_survivor": event.get("possible_truncated_survivor"),
                                           "retained_candidate_uid": event.get("retained_candidate_uid")})
        if len(policies) != 1 or any(model != models[0] for model in models[1:]):
            raise ValueError("Mapping label mixes incompatible model/policy protocols")
    if tile_mapping:
        mapping_frame = pd.DataFrame(tile_mapping)
        if any(group.cache_path.dropna().nunique() > 1 for _, group in mapping_frame.groupby("tile_id")):
            raise ValueError("Mapping policies were not applied to the identical per-tile native cache")
        mapping_frame.to_csv(output / "mapping_per_tile.csv", index=False)
        aggregate_mapping(mapping_frame).to_csv(output / "mapping_totals.csv", index=False)
        pd.DataFrame(mapping_events).to_csv(output / "mapping_candidate_events.csv", index=False)
    summaries = []
    if args.assembled:
        for directory in args.assembled:
            primary, descriptor = verify_finished_assembly(directory.resolve(), expected_tiles, register)
            summaries.append(primary)
            descriptors.append(descriptor)
        first = descriptors[0]
        if any(d["common_membership"] != first["common_membership"] or d["selection_protocol"] != first["selection_protocol"]
               or d["fixed_denominators"] != first["fixed_denominators"] for d in descriptors[1:]):
            raise ValueError("Full/protected development comparisons do not share registry, whitelist and fixed reference denominators")
        combined = pd.concat(summaries, ignore_index=True)
        unique = []
        for method, group in combined.groupby("method", sort=False):
            if len(group) > 1:
                for metric in METRICS:
                    if not np.allclose(group[metric].to_numpy(float), group[metric].iloc[0], rtol=0, atol=1e-10):
                        raise ValueError(f"Shared raw/control metric changed between route assemblies: {method} {metric}")
                for field in ("n_gt", "n_final_unique", "n_matched", "n_fp", "n_fn", "n_missing_truth", "n_missing_recovered"):
                    if not group[field].eq(group[field].iloc[0]).all():
                        raise ValueError(f"Shared raw/control denominator changed: {method} {field}")
            unique.append(group.iloc[0])
        combined = pd.DataFrame(unique)
        if not set(PRIMARY_METHODS) <= set(combined.method):
            raise ValueError("Completed raw SAM3/simple/full/OSM-only development routes are all required")
        combined.to_csv(output / "development_metrics.csv", index=False)
        comparisons = compare_routes(combined)
        comparisons.to_csv(output / "development_comparisons.csv", index=False)
    write_json(output / "summary_metadata.json", {"status": "pass", "phase": "development", "tiles": sorted(expected_tiles),
                                                  "source_assemblies": descriptors, "inputs": inputs,
                                                  "finished_utc": datetime.now(timezone.utc).isoformat(),
                                                  "truth_opened": False, "matching_or_inference": False,
                                                  "parameters_selected": False})
    print(json.dumps({"status": "pass", "mapping_labels": len(args.mapping), "assembled_sources": len(descriptors), "formal_decision": "not automatically selected"}), flush=True)


if __name__ == "__main__":
    main()
