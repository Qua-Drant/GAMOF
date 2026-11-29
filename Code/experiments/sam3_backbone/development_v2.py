"""Execute the predeclared SAM3 development protocol; never formal tiles.

One global sampled prior is supplied to all contexts. Append membership is
decided against that same prior before geometry processing or reference access.
"""
from __future__ import annotations

import argparse
import ast
import copy
from contextlib import ExitStack, contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from Code.experiment import osm_subset, require_output_path
from Code.geometry import validate_buildings, write_native_gpkg
from Code.native_candidates import json_finite
from Code.pipeline import run, preserve_native_stage
from Code.experiments.sam3_backbone.run_cached_tile import configuration


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_finite(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + '\n', encoding='utf8')


def artifact(relative):
    # Protocol roots may be given as ${ENV_VAR} placeholders (see README).
    path = ROOT / os.path.expandvars(str(relative))
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_protocol(path):
    plan = json.loads(Path(path).read_text(encoding='utf8'))
    metadata = pd.read_csv(ROOT / 'Dataset/metadata.csv')
    from Code.experiments.sam3_backbone.evaluate_development_v2 import validate_protocol
    validate_protocol(plan, metadata)
    return plan, metadata.set_index('tile_id').loc[plan['tiles']].reset_index()


def overlap_selection(prior, native):
    """Truth-free append selection and unambiguous OSM alternative proposals."""
    appended, alternatives, decisions = [], {}, []
    for _, row in native.iterrows():
        overlapping = [int(i) for i in prior.sindex.query(row.geometry, predicate='intersects')
                       if row.geometry.intersection(prior.geometry.iloc[i]).area > 0]
        if not overlapping:
            appended.append(str(row.building_id))
            action = 'append'
        elif len(overlapping) == 1:
            uid = str(prior.building_id.iloc[overlapping[0]])
            alternatives.setdefault(uid, []).append({'candidate_uid': str(row.building_id),
                                                      'geometry_wkb': row.geometry.wkb_hex})
            action = 'single_prior_alternative'
        else:
            action = 'ambiguous_multiple_prior_overlap'
        decisions.append({'candidate_uid': str(row.building_id), 'action': action,
                          'overlapping_prior_ids': '|'.join(str(prior.building_id.iloc[i]) for i in overlapping)})
    return appended, alternatives, pd.DataFrame(decisions)


def prepare(plan, metadata, output):
    inputs = output / 'inputs'
    if (inputs / 'prepared.json').is_file():
        previous = json.loads((inputs / 'protocol.json').read_text(encoding='utf8'))
        if previous != plan:
            raise ValueError('Existing development inputs use a different protocol')
        for scenario in plan['stress_scenarios']:
            folder = inputs / scenario['name']
            target = folder / 'native_append_whitelist_v2.json'
            if not target.exists():
                payload = json.loads((folder / 'native_append_whitelist.json').read_text(encoding='utf8'))
                payload['selection_protocol'] = {'protocol_id': plan['protocol_id'], 'phase': 'development',
                    'selected_tiles': plan['tiles'], 'scenario': scenario, 'truth_used': False}
                write_json(target, payload)
        return
    if inputs.exists():
        raise FileExistsError('Incomplete prepared inputs must be inspected; use a new output version')
    inputs.mkdir(parents=True)
    write_json(inputs / 'protocol.json', plan)
    registry = artifact(plan['registry_root'])
    native = gpd.read_file(registry / 'regional/Brooklyn/common_native.gpkg')
    prior = gpd.read_file(ROOT / 'Dataset/regions/Brooklyn/osm_master.gpkg').to_crs(native.crs)
    prior = prior.loc[prior.owner_tile_id.astype(str).isin(plan['tiles'])].copy()
    prior['source'] = 'OSM'
    prior['building_id'] = prior.building_id.astype(str)
    prior = prior.sort_values('building_id').reset_index(drop=True)
    if prior.building_id.duplicated().any():
        raise ValueError('Original prior contains repeated identities')
    coverage = gpd.GeoDataFrame(pd.concat([gpd.read_file(ROOT / 'Dataset' / row.dataset_path / 'coverage.gpkg')
                                          .to_crs(native.crs) for row in metadata.itertuples()], ignore_index=True),
                               geometry='geometry', crs=native.crs)
    validate_buildings(prior)
    validate_buildings(native)
    write_native_gpkg(native, inputs / 'common_native.gpkg')
    write_native_gpkg(coverage, inputs / 'evaluation_roi.gpkg')
    write_native_gpkg(prior, inputs / 'original_selected_prior.gpkg')
    counts = []
    for scenario in plan['stress_scenarios']:
        folder = inputs / scenario['name']
        folder.mkdir()
        sampled = osm_subset(prior, scenario['fraction'], scenario['seed']).reset_index(drop=True)
        append_ids, alternatives, decisions = overlap_selection(sampled, native)
        added = native.loc[native.building_id.astype(str).isin(append_ids)].copy()
        appended = gpd.GeoDataFrame(pd.concat([sampled, added], ignore_index=True), geometry='geometry', crs=prior.crs)
        write_native_gpkg(sampled, folder / 'prior.gpkg')
        write_native_gpkg(appended, folder / 'append.gpkg')
        decisions.to_csv(folder / 'candidate_decisions.csv', index=False)
        write_json(folder / 'alternatives.json', alternatives)
        write_json(folder / 'native_append_whitelist_v2.json', {
            'schema_version': 'gamof-native-candidate-whitelist-v1',
            'purpose': 'Scenario append membership against the original global sampled prior',
            'selection_protocol': {'protocol_id': plan['protocol_id'], 'phase': 'development',
                'selected_tiles': plan['tiles'], 'scenario': scenario, 'truth_used': False},
            'tiles': {tile: sorted(added.loc[added.source_tile.eq(tile), 'building_id'].astype(str))
                      for tile in plan['tiles']}})
        counts.append(scenario | {'prior_n': len(sampled), 'native_n': len(native), 'appended_n': len(added),
                                  'alternative_prior_n': len(alternatives),
                                  'alternative_proposals_n': sum(map(len, alternatives.values()))})
    write_json(inputs / 'prepared.json', {'status': 'pass', 'truth_accessed': False, 'scenarios': counts,
                                          'original_prior_n': len(prior), 'native_n': len(native)})


def completed_job_folder(output, scenario, method, tile):
    base = output / 'tiles' / scenario / method / tile
    completed = []
    for path in [base, *sorted(base.glob('attempt_*'))]:
        state = path / 'status.json'
        if state.is_file() and json.loads(state.read_text(encoding='utf8')).get('state') == 'complete':
            completed.append(path)
    if len(completed) > 1:
        raise ValueError(f'Multiple complete attempts for {scenario}/{method}/{tile}')
    return completed[0] if completed else None


def job_configuration(plan, output, scenario, method, tile):
    folder = output / 'inputs' / scenario
    config, metadata = configuration(tile, artifact(plan['cache_root']) / tile / 'cache.json',
                                     whitelist=folder / 'native_append_whitelist_v2.json',
                                     mapping_policy=plan['mapping_policy'])
    if tile not in plan['tiles'] or metadata['split'] != 'brooklyn_dev':
        raise ValueError('Formal tile blocked before execution')
    config['inputs'].update(buildings=str(folder / 'prior.gpkg'), layer='buildings')
    config['native_safety'] = {'enabled': True}
    config['experiment'].update(experiment_id=plan['protocol_id'], phase='development',
                                scenario=scenario, mechanism_variant=method, osm_fraction=1.0,
                                deduplicate_osm=False)
    config['height']['preserve_all_on_support_failure'] = True
    config['dl']['quality_filter'].update(enabled=False, screening_enabled=False, smoothing_enabled=False,
                                         partition_overlap_enabled=False)
    config['alignment'].update(use_consensus=method not in {'no_consensus', 'selected_no_consensus'}, geometry_update_existing_only=True,
                                native_safety={'enabled': True}, workers=2, backend='thread')
    config['acm'].update(native_safety_enabled=True, deformation_existing_only=True,
                         deformation_enabled=method != 'no_contour_deformation',
                         regularization_enabled=False, workers=1, backend='thread')
    if method == 'dsm_score_off':
        config['alignment']['height_weight'] = 0.0
    selected = None
    if method == 'selected_no_consensus':
        selected = selected_configuration(output)
    if method == 'guarded_overlap' or selected == 'guarded_overlap':
        config['acm']['native_instance_alternatives'] = json.loads((folder / 'alternatives.json').read_text(encoding='utf8'))
    if method in {'guarded_overlap', 'no_contour_deformation'}:
        source = completed_job_folder(output, scenario, 'guarded', tile)
        if source is None:
            raise ValueError('Registration parent must complete before reuse')
        config['experiment']['registration_reuse'] = str(source / 'pipeline')
    if method == 'selected_no_consensus':
        source = completed_job_folder(output, scenario, 'no_consensus', tile)
        if source is None:
            raise ValueError('The common-parent consensus ablation must complete first')
        config['experiment']['registration_reuse'] = str(source / 'pipeline')
        config['experiment']['validation_parent'] = selected
        config['experiment']['used_for_configuration_selection'] = False
    return config


def selected_configuration(output):
    selection = json.loads((output / 'evaluation/selection.json').read_text(encoding='utf8'))
    if selection.get('status') != 'pass' or selection.get('decision') != 'selected':
        raise ValueError('Post-selection validation requires a finished eligible selection')
    selected = selection.get('selected_configuration')
    if selected not in {'guarded', 'guarded_overlap'}:
        raise ValueError('Unknown selected configuration')
    return selected


def validate_selected_consensus(plan, output, protocol_path, workers):
    """Validate the chosen configuration without changing the choice or grid."""
    selected = selected_configuration(output)
    target = output / 'selected_consensus_ablation'
    if target.exists():
        raise FileExistsError('Completed validation outputs are read-only')
    # This single controlled validation is derived after selecting the method;
    # it cannot enter the fixed two-candidate selection or relax its rule.
    write_json(output / 'selected_consensus_ablation_plan.json', {
        'phase': 'development', 'parent': selected, 'only_change': 'alignment.use_consensus=False',
        'tiles': plan['tiles'], 'scenario': 'full', 'parameters_unchanged': True,
        'used_for_configuration_selection': False, 'formal_execution_authorized': False})
    jobs = [('full', 'selected_no_consensus', tile) for tile in plan['tiles']]
    run_jobs(plan, output, protocol_path, jobs, workers)
    assemble(plan, output, 'full', 'selected_no_consensus')
    from Code.experiments.sam3_backbone.evaluate_development_v2 import evaluate_frame
    from Code.evaluation import prepare as prepare_evaluation
    roi = gpd.read_file(output / 'inputs/evaluation_roi.gpkg')
    truth = prepare_evaluation(gpd.read_file(ROOT / 'results/study_20260929/truth/Brooklyn/truth.gpkg',
                                             layer='T_auto'), str(roi.crs), 'building_id')
    prediction = gpd.read_file(output / 'assembled/full/selected_no_consensus.gpkg')
    record, matches, boundaries = evaluate_frame(prediction, truth, roi, method='selected_no_consensus')
    parent = json.loads((output / 'evaluation/full' / selected / 'metrics.json').read_text(encoding='utf8'))
    target.mkdir()
    write_json(target / 'metrics.json', record | {'parent': selected, 'used_for_configuration_selection': False,
        'parent_minus_consensus_off': {key: parent[key] - record[key]
                                      for key in plan['evaluation']['primary_metrics']},
        'invariants_path': 'assembled/full/selected_no_consensus.invariants.json'})
    matches.to_csv(target / 'matches.csv', index=False)
    pd.DataFrame(boundaries).to_csv(target / 'boundary.csv', index=False)


def execute_job(plan, output, scenario, method, tile):
    folder = output / 'tiles' / scenario / method / tile
    if completed_job_folder(output, scenario, method, tile) is not None:
        raise FileExistsError('A complete tile is read-only')
    if folder.exists():
        attempts = [folder, *sorted(folder.glob('attempt_*'))]
        for attempt in attempts:
            state = attempt / 'status.json'
            if not state.is_file() or json.loads(state.read_text(encoding='utf8')).get('state') != 'failed':
                raise RuntimeError(f'Unfinished attempt requires inspection: {attempt}')
        folder = folder / f'attempt_{len(attempts) + 1:02d}'
    folder.mkdir(parents=True)
    config = job_configuration(plan, output, scenario, method, tile)
    write_json(folder / 'configuration.json', config)
    write_json(folder / 'status.json', {'state': 'running'})
    try:
        final = run(config, folder / 'pipeline')
        write_json(folder / 'status.json', {'state': 'complete', 'objects_n': len(final), 'tile': tile,
                                           'scenario': scenario, 'method': method})
    except Exception as error:
        write_json(folder / 'status.json', {'state': 'failed', 'error': repr(error)})
        raise


def assemble(plan, output, scenario, method, *, inputs_root=None):
    folder = output / 'assembled' / scenario
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f'{method}.gpkg'
    if target.exists():
        audit = json.loads(target.with_suffix('.invariants.json').read_text(encoding='utf8'))
        if audit.get('status') != 'pass':
            raise ValueError('Existing assembly has not passed invariants')
        return
    baseline = gpd.read_file((Path(inputs_root) if inputs_root is not None else output / 'inputs') /
                             scenario / 'append.gpkg')
    prior = baseline.loc[baseline.source.eq('OSM')].copy()
    native = baseline.loc[baseline.source.eq('DL')].copy()
    frames, stage_checks, event_frames = {}, [], []
    for tile in plan['tiles']:
        job = completed_job_folder(output, scenario, method, tile)
        if job is None:
            raise ValueError(f'No completed tile: {scenario}/{method}/{tile}')
        state = json.loads((job / 'status.json').read_text(encoding='utf8'))
        if state['state'] != 'complete':
            raise ValueError(f'Incomplete tile {job}')
        frames[tile] = gpd.read_file(job / 'pipeline/buildings.gpkg')
        initial = gpd.read_file(job / 'pipeline/stages.gpkg', layer='completed')
        expected = set(initial.building_id.astype(str))
        native_initial = initial.loc[initial.source.eq('DL')].set_index('building_id')
        for layer in ['initial_roofs', 'registered', 'refined', 'export']:
            frame = gpd.read_file(job / 'pipeline/stages.gpkg', layer=layer)
            identities = set(frame.building_id.astype(str))
            if identities != expected or frame.building_id.duplicated().any():
                raise AssertionError(f'{tile}/{layer}: append identities changed')
            by_id = frame.set_index('building_id')
            for uid, row in native_initial.iterrows():
                if by_id.loc[uid].geometry.wkb_hex != row.geometry.wkb_hex:
                    raise AssertionError(f'{tile}/{layer}: native geometry changed')
            stage_checks.append({'tile': tile, 'stage': layer, 'objects_n': len(frame), 'identities_preserved': True,
                                 'native_geometry_preserved': True})
        diag_path = job / 'pipeline/diagnostics.csv'
        if diag_path.is_file():
            diag = pd.read_csv(diag_path, low_memory=False)
            diag['run_tile'] = tile
            event_frames.append(diag)
    rows = []
    for _, row in prior.iterrows():
        owner_frame = frames[str(row.owner_tile_id)]
        candidates = owner_frame.loc[owner_frame.building_id.astype(str).eq(str(row.building_id))]
        if len(candidates) != 1:
            raise AssertionError(f'Original OSM owner identity missing or repeated: {row.building_id}')
        chosen = candidates.iloc[0].copy()
        chosen['owner_tile_id'] = row.owner_tile_id
        rows.append(chosen)
    for _, row in native.iterrows():
        source = frames[str(row.source_tile)]
        candidates = source.loc[source.building_id.astype(str).eq(str(row.building_id))]
        if len(candidates) != 1 or candidates.iloc[0].geometry.wkb_hex != row.geometry.wkb_hex:
            raise AssertionError(f'Append native identity/geometry missing: {row.building_id}')
        chosen = candidates.iloc[0].copy()
        chosen['owner_tile_id'] = row.owner_tile_id
        rows.append(chosen)
    final = gpd.GeoDataFrame(rows, geometry='geometry', crs=baseline.crs) if rows else baseline.copy()
    # Independent tile proposals can conflict after selecting different owners.
    # Use the same guard again against the jointly valid original append frame.
    regional_events = []
    source_job = completed_job_folder(output, scenario, method, plan['tiles'][0])
    source_config = json.loads((source_job / 'configuration.json').read_text(encoding='utf8'))
    final = preserve_native_stage(baseline, final, stage='regional_assembly', diagnostics=regional_events,
                                  overlap_tolerance_m2=source_config['acm'].get('overlap_tolerance_m2', 0.0))
    if set(final.building_id) != set(baseline.building_id) or final.building_id.duplicated().any():
        raise AssertionError('Regional append identity invariant failed')
    write_native_gpkg(final, target)
    pd.DataFrame(stage_checks).to_csv(target.with_suffix('.stages.csv'), index=False)
    if event_frames:
        pd.concat(event_frames, ignore_index=True).to_csv(target.with_suffix('.events.csv'), index=False)
    write_json(target.with_suffix('.regional_guard.json'), regional_events)
    write_json(target.with_suffix('.invariants.json'), {'status': 'pass', 'scenario': scenario, 'method': method,
               'original_prior_n': len(prior), 'appended_native_n': len(native), 'final_n': len(final),
               'all_stage_identity_checks_n': len(stage_checks), 'identity_preserved': True,
               'original_owner_preserved': True, 'native_geometry_preserved': True,
               'regional_collision_guard_enabled': True, 'regional_rollbacks_n': len(regional_events),
               'configuration_selection_used_truth': False})


def run_jobs(plan, output, protocol_path, jobs, workers, *, protocol_option='--protocol'):
    pending, complete = [], []
    for scenario, method, tile in jobs:
        if completed_job_folder(output, scenario, method, tile) is not None:
            complete.append((scenario, method, tile))
        else:
            pending.append((scenario, method, tile))
    start = time.monotonic()
    errors = []
    def launch(job):
        scenario, method, tile = job
        environment = os.environ | {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
            'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
        result = subprocess.run([sys.executable, '-B', str(Path(__file__)), protocol_option, str(protocol_path),
                                 '--output-root', str(output), '--job', scenario, method, tile],
                                cwd=ROOT, env=environment, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f'{job}: {result.stderr[-3500:]}')
        return job
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(launch, job): job for job in pending}
        for future in as_completed(futures):
            try:
                complete.append(future.result())
            except Exception as error:
                errors.append({'job': futures[future], 'error': repr(error)})
            state = {'state': 'running', 'phase': 'development', 'jobs_n': len(jobs),
                     'complete_n': len(complete), 'errors': errors, 'elapsed_s': time.monotonic() - start,
                     'last_job': futures[future]}
            write_json(output / 'progress.json', state)
            print(json.dumps(state), flush=True)
    if errors:
        raise RuntimeError('Development batch contains explicit implementation/runtime failures')


def load_supplement(path):
    """Keep the supplemental mechanism tests outside the original selection."""
    supplement = json.loads(Path(path).read_text(encoding='utf8'))
    if (supplement.get('protocol_id') != 'gamof-sam3-development-supplement-v1'
            or supplement.get('phase') != 'development'
            or supplement.get('allow_formal_execution') is not False
            or supplement.get('automatic_configuration_selection') is not False):
        raise ValueError('Only the declared development supplement is supported')
    plan, metadata = load_protocol(ROOT / supplement['parent_protocol'])
    parent = (ROOT / supplement['parent_results']).resolve()
    if parent != (ROOT / plan['output_root']).resolve():
        raise ValueError('Supplement parent differs from the completed protocol')
    output = require_output_path(ROOT / supplement['output_root'], inputs=[parent], allow_existing=True)
    if output == parent or output.is_relative_to(parent):
        raise ValueError('Supplement must not overwrite the original results')
    return supplement, plan, metadata, parent, output


def native_regularization_eligible(frame, native):
    """Use actual SAM3 geometry rather than a stale alternative-accepted flag."""
    registry = native.set_index(native.building_id.astype(str))
    selected = []
    for row in frame.itertuples():
        uid = str(row.building_id)
        candidate = uid if row.source == 'DL' else str(getattr(row, 'native_alternative_uid', ''))
        if candidate in registry.index and row.geometry.wkb_hex == registry.loc[candidate].geometry.wkb_hex:
            selected.append(uid)
    return selected


def assert_same_identity_geometry(expected, observed):
    """A replay is evidence only if every ID/source/geometry matches exactly."""
    left, right = (x.set_index(x.building_id.astype(str)) for x in (expected, observed))
    if (left.index.duplicated().any() or right.index.duplicated().any()
            or set(left.index) != set(right.index)):
        raise AssertionError('Replay identities differ')
    changed = [uid for uid in left.index
               if (str(left.loc[uid, 'source']) != str(right.loc[uid, 'source'])
                   or left.loc[uid].geometry.wkb_hex != right.loc[uid].geometry.wkb_hex)]
    if changed:
        raise AssertionError(f'Replay source/geometry differs: {changed[:12]} ({len(changed)} total)')
    for column in ('owner_tile_id', 'source_tile', 'roof_z'):
        if (column in left) != (column in right):
            raise AssertionError(f'Replay metadata field differs: {column}')
        if column not in left:
            continue
        for uid in left.index:
            a, b = left.at[uid, column], right.at[uid, column]
            both_missing = pd.isna(a) and pd.isna(b)
            if not both_missing and (pd.isna(a) or pd.isna(b) or a != b):
                raise AssertionError(f'Replay metadata differs: {uid}/{column}')


def merge_supplement_rows(proposal, changes, *, native_only):
    """Carry the state of a proposed geometry, preserving identity attributes."""
    immutable = ('building_id', 'source', 'owner_tile_id', 'source_tile')
    for _, row in changes.iterrows():
        uid = str(row.building_id)
        if uid not in proposal.index:
            raise AssertionError('Proposal introduced an identity')
        for column in immutable:
            if column not in row or column not in proposal:
                continue
            old, new = proposal.at[uid, column], row[column]
            if not (pd.isna(old) and pd.isna(new)) and (pd.isna(old) or pd.isna(new) or old != new):
                raise AssertionError(f'Proposal changed immutable {uid}/{column}')
        columns = ['geometry', 'native_regularization_status'] if native_only else list(changes.columns)
        for column in columns:
            if column in immutable:
                continue
            if column != 'geometry':
                if column not in proposal:
                    proposal[column] = pd.Series(None, index=proposal.index, dtype=object)
            try:
                proposal.at[uid, column] = row[column]
            except TypeError:
                if column == 'geometry':
                    raise
                proposal[column] = proposal[column].astype(object)
                proposal.at[uid, column] = row[column]
    return proposal


@contextmanager
def supplement_context(config):
    """Exactly the production optical-gradient and RPC projection context."""
    import rasterio
    from pyproj import Transformer
    from rasterio.transform import RPCTransformer
    from Code.pipeline import image_gradient, rpc_projector
    from Code.raster import rpc_pixels
    with ExitStack() as stack:
        image = stack.enter_context(rasterio.open(config['inputs']['image']))
        dsm = stack.enter_context(rasterio.open(config['inputs']['dsm']))
        transform = Transformer.from_crs(config['crs'], 4326, always_xy=True)
        if rpc_projector is None:
            rpc = stack.enter_context(RPCTransformer(image.rpcs))
            forward = lambda points: rpc_pixels(rpc, points)
        else:
            forward = rpc_projector(image.rpcs)
        def project(xy, z):
            lon, lat = transform.transform(*np.asarray(xy).T)
            return forward(np.column_stack((lon, lat, np.broadcast_to(z, len(lon)))))
        project.rpc_metadata = image.rpcs
        yield dsm, image_gradient(image, config['image']), project


def execute_supplement_tile(protocol_path, tile):
    supplement, plan, _, parent, output = load_supplement(protocol_path)
    if tile not in plan['tiles']:
        raise ValueError('Only declared development tiles may execute')
    folder = output / 'variants/tile_proposals' / tile
    state_file = folder / 'status.json'
    if state_file.exists():
        raise FileExistsError('Supplement tile output is read-only; inspect before resuming')
    folder.mkdir(parents=True, exist_ok=True)
    write_json(state_file, {'state': 'running', 'tile': tile, 'phase': 'development'})
    from Code.refinement import guard_native_boundaries, refine_buildings
    from Code.reconstruction import estimate_roofs_checked
    native = gpd.read_file(parent / 'inputs/common_native.gpkg')
    full_config = job_configuration(plan, parent, 'full', 'guarded_overlap', tile)
    diagnostics, runtime, checks = [], [], []
    start = time.monotonic()
    try:
        with supplement_context(full_config) as (dsm, gradient, project):
            for scenario in (x['name'] for x in plan['stress_scenarios']):
                config = job_configuration(plan, parent, scenario, 'guarded_overlap', tile)
                if any(config[section] != full_config[section] for section in ('image', 'alignment', 'crs')):
                    raise ValueError('A reused raster context differs scientifically')
                base = gpd.read_file(parent / 'assembled' / scenario / 'guarded_overlap.gpkg')
                eligible = set(native_regularization_eligible(base, native))
                owned = {str(row.building_id) for row in base.itertuples()
                         if str(getattr(row, 'source_tile', '')) == tile and row.source == 'DL'
                         or str(getattr(row, 'owner_tile_id', '')) == tile and row.source == 'OSM'}
                eligible &= owned
                before = time.monotonic()
                events = []
                proposed = guard_native_boundaries(base, dsm, gradient, project, eligible_ids=eligible,
                    config=config['acm'], registration_config=config['alignment'], diagnostics=events)
                for event in events:
                    event.update(scenario=scenario, run_tile=tile)
                diagnostics.extend(events)
                proposed = proposed.loc[proposed.building_id.astype(str).isin(eligible)].copy()
                if len(proposed):
                    write_native_gpkg(proposed, folder / 'proposals.gpkg', layer=scenario)
                runtime.append({'tile': tile, 'scenario': scenario, 'stage': 'native_boundary_proposal',
                                'eligible_n': len(eligible), 'seconds': time.monotonic() - before})

            # A separate attribution control restores only OSM regularization.
            # First reproduce the saved disabled branch before enabling it.
            source = completed_job_folder(parent, 'full', 'guarded_overlap', tile) / 'pipeline'
            registered = gpd.read_file(source / 'stages.gpkg', layer='registered')
            saved = gpd.read_file(source / 'buildings.gpkg')
            controlled = None
            for enabled in (False, True):
                config = copy.deepcopy(full_config)
                config['acm']['regularization_enabled'] = enabled
                events, before = [], time.monotonic()
                refined = refine_buildings(registered.copy(), dsm, gradient, project, config=config['acm'],
                    skip_unsupported=True, diagnostics=events, registration_config=config['alignment'])
                refined, rollbacks = estimate_roofs_checked(refined, dsm, previous=registered,
                    skip_unsupported=True, diagnostics=events, stage='refined_roofs', cache={},
                    drop_threshold_m=config['height'].get('consistency_drop_m', 2.0),
                    preserve_existing_on_support_failure=config['height'].get('preserve_existing_on_support_failure', False),
                    preserve_all_on_support_failure=True, **config['height']['roof'])
                refined = preserve_native_stage(registered, refined, stage='refined', diagnostics=events,
                    overlap_tolerance_m2=config['acm'].get('overlap_tolerance_m2', 0.0))
                if not enabled:
                    assert_same_identity_geometry(saved, refined)
                    checks.append({'tile': tile, 'disabled_replay_exact': True, 'objects_n': len(saved)})
                else:
                    controlled = refined.loc[refined.source.eq('OSM') &
                        refined.owner_tile_id.astype(str).eq(tile)].copy()
                    if len(controlled):
                        write_native_gpkg(controlled, folder / 'proposals.gpkg', layer='osm_legacy_control')
                for event in events:
                    event.update(scenario='full', run_tile=tile, control_regularization_enabled=enabled)
                diagnostics.extend(events)
                runtime.append({'tile': tile, 'scenario': 'full', 'stage': 'osm_regularization_control',
                                'enabled': enabled, 'height_rollbacks': rollbacks,
                                'seconds': time.monotonic() - before})
        pd.DataFrame(diagnostics).to_csv(folder / 'diagnostics.csv', index=False)
        pd.DataFrame(runtime).to_csv(folder / 'runtime.csv', index=False)
        write_json(state_file, {'state': 'complete', 'tile': tile, 'phase': 'development',
            'replay_checks': checks, 'runtime_seconds': time.monotonic() - start,
            'formal_tiles_executed': 0})
    except Exception as error:
        write_json(state_file, {'state': 'failed', 'tile': tile, 'error': repr(error)})
        raise


def assemble_supplement(protocol_path):
    supplement, plan, _, parent, output = load_supplement(protocol_path)
    from Code.refinement import finalize_native_boundary_proposals
    from Code.experiments.sam3_backbone.evaluate_development_v2 import evaluate_frame, METRICS
    from Code.evaluation import prepare as prepare_evaluation
    import pyogrio
    roi = gpd.read_file(parent / 'inputs/evaluation_roi.gpkg')
    truth = prepare_evaluation(gpd.read_file(ROOT / 'results/study_20260929/truth/Brooklyn/truth.gpkg',
                              layer='T_auto'), str(roi.crs), 'building_id')
    native = gpd.read_file(parent / 'inputs/common_native.gpkg')
    records = []
    for scenario in (x['name'] for x in plan['stress_scenarios']):
        base = gpd.read_file(parent / 'assembled' / scenario / 'guarded_overlap.gpkg')
        methods = ['guarded_overlap_native_regularized']
        if scenario == 'full':
            methods.append('guarded_overlap_osm_legacy_regularization')
        for method in methods:
            folder = output / 'variants' / scenario / method
            if folder.exists():
                raise FileExistsError('Completed supplemental vectors are read-only')
            proposal = base.copy().set_index(base.building_id.astype(str))
            events, replay_checks = [], []
            layer = scenario if method.endswith('native_regularized') else 'osm_legacy_control'
            for tile in plan['tiles']:
                source = output / 'variants/tile_proposals' / tile
                state = json.loads((source / 'status.json').read_text(encoding='utf8'))
                if state['state'] != 'complete':
                    raise ValueError(f'Incomplete development proposals: {tile}')
                replay_checks.extend(state['replay_checks'])
                vector = source / 'proposals.gpkg'
                if vector.exists() and layer in set(pyogrio.list_layers(vector)[:, 0]):
                    changes = gpd.read_file(vector, layer=layer)
                    proposal = merge_supplement_rows(proposal, changes,
                        native_only=method.endswith('native_regularized'))
                if method.endswith('native_regularized'):
                    frame = pd.read_csv(source / 'diagnostics.csv', low_memory=False)
                    if len(frame) and 'scenario' in frame:
                        frame = frame.loc[frame.scenario.eq(scenario) &
                                          frame.stage.eq('native_boundary_regularization')]
                        events.extend(frame.to_dict('records'))
            config = job_configuration(plan, parent, scenario, 'guarded_overlap', plan['tiles'][0])
            proposal = proposal.reset_index(drop=True)
            if method.endswith('native_regularized'):
                eligible = set(native_regularization_eligible(base, native))
                identifiers = [str(event['building_id']) for event in events]
                if set(identifiers) != eligible or len(identifiers) != len(set(identifiers)):
                    raise AssertionError('Native boundary context is missing or duplicated')
                original = base.set_index(base.building_id.astype(str))
                for event in events:
                    row = original.loc[str(event['building_id'])]
                    expected_tile = row.source_tile if row.source == 'DL' else row.owner_tile_id
                    if event['run_tile'] != expected_tile or expected_tile not in plan['tiles']:
                        raise AssertionError('Native boundary proposal used a different source/owner context')
                final = finalize_native_boundary_proposals(base, proposal, config=config['acm'], diagnostics=events)
                changed = {str(a.building_id) for a, b in zip(base.itertuples(), final.itertuples())
                           if a.geometry.wkb_hex != b.geometry.wkb_hex}
                if not changed <= eligible:
                    raise AssertionError('Native regularization changed a nonnative geometry')
            else:
                append = gpd.read_file(parent / 'inputs' / scenario / 'append.gpkg')
                final = preserve_native_stage(append, proposal, stage='regional_assembly', diagnostics=events,
                                             overlap_tolerance_m2=config['acm'].get('overlap_tolerance_m2', 0.0))
                changed = {str(a.building_id) for a, b in zip(base.itertuples(), final.itertuples())
                           if a.geometry.wkb_hex != b.geometry.wkb_hex}
                if any(final.loc[final.building_id.astype(str).eq(uid), 'source'].iloc[0] != 'OSM' for uid in changed):
                    raise AssertionError('OSM attribution control changed native additions')
            if (list(base.building_id) != list(final.building_id) or base.building_id.duplicated().any()
                    or not base.source.equals(final.source) or not base.owner_tile_id.equals(final.owner_tile_id)):
                raise AssertionError('Supplement changed IDs/source/original owners')
            validate_buildings(final)
            folder.mkdir(parents=True)
            write_native_gpkg(final, folder / 'buildings.gpkg')
            pd.DataFrame(events).to_csv(folder / 'decisions.csv', index=False)
            write_json(folder / 'invariants.json', {'status': 'pass', 'identities_preserved': True,
                'original_owner_preserved': True, 'deleted_n': 0, 'changed_n': len(changed),
                'changed_ids': sorted(changed), 'disabled_replay_checks': replay_checks if scenario == 'full' else [],
                'truth_used_for_geometry_decisions': False, 'formal_tiles_executed': 0})
            record, matches, boundaries = evaluate_frame(final, truth, roi, method=method)
            original = json.loads((parent / 'evaluation' / scenario / 'guarded_overlap/metrics.json').read_text(encoding='utf8'))
            append_record = json.loads((parent / 'evaluation' / scenario / 'append/metrics.json').read_text(encoding='utf8'))
            record.update(scenario=scenario, invariant_status='pass', changed_n=len(changed),
                parent_deltas={key: record[key] - original[key] for key in METRICS},
                append_deltas={key: record[key] - append_record[key] for key in METRICS},
                noninferior_to_append=all(record[key] >= append_record[key] - 1e-12 for key in METRICS),
                used_for_automatic_selection=False)
            write_json(folder / 'metrics.json', record)
            matches.to_csv(folder / 'matches.csv', index=False)
            pd.DataFrame(boundaries).to_csv(folder / 'boundary.csv', index=False)
            records.append(record)
    pd.DataFrame(records).to_csv(output / 'variants/metrics.csv', index=False)
    write_json(output / 'variants/completed.json', {'status': 'pass', 'phase': 'development',
        'records_n': len(records), 'formal_tiles_executed': 0, 'user_final_configuration_pending': True})


def run_supplement(protocol_path, workers, tile=None):
    supplement, plan, _, parent, output = load_supplement(protocol_path)
    if tile:
        return execute_supplement_tile(protocol_path, tile)
    if not 1 <= workers <= 16:
        raise ValueError('Use 1 to 16 development jobs')
    if (output / 'variants/completed.json').exists():
        raise FileExistsError('Completed supplement is read-only')
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / 'variants/protocol.json'
    if frozen.exists() and json.loads(frozen.read_text(encoding='utf8')) != supplement:
        raise ValueError('Supplement protocol changed after execution')
    if not frozen.exists():
        write_json(frozen, supplement)
    pending = []
    for current in plan['tiles']:
        status = output / 'variants/tile_proposals' / current / 'status.json'
        if not status.exists():
            pending.append(current)
        elif json.loads(status.read_text(encoding='utf8'))['state'] != 'complete':
            raise RuntimeError(f'Inspect failed supplemental tile before resuming: {current}')
    def launch(current):
        environment = os.environ | {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
            'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
        result = subprocess.run([sys.executable, '-B', str(Path(__file__)), '--supplement-protocol',
            str(Path(protocol_path).resolve()), '--supplement-tile', current], cwd=ROOT, env=environment,
            capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f'{current}: {result.stderr[-4500:]}')
        return current
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(launch, current): current for current in pending}
        for future in as_completed(futures):
            try:
                print(json.dumps({'supplement_tile_complete': future.result()}), flush=True)
            except Exception as error:
                errors.append({'tile': futures[future], 'error': repr(error)})
    if errors:
        write_json(output / 'variants/failures.json', errors)
        raise RuntimeError(f'Supplemental implementation/runtime failures: {errors}')
    assemble_supplement(protocol_path)


def validate_supplement(protocol_path):
    """Reconcile live control metadata and independently check all new exports.

    This final production step never updates the completed parent experiments.
    Geometry and its measured metrics must already be identical; only metadata
    from the actual controlled refinement is carried into the derived export.
    """
    _, plan, _, parent, output = load_supplement(protocol_path)
    if not (output / 'variants/completed.json').exists():
        raise ValueError('Complete the supplemental computations before export validation')
    target = output / 'variants/validation.json'
    if target.exists():
        raise FileExistsError('Validated supplemental export is read-only')
    native = gpd.read_file(parent / 'inputs/common_native.gpkg')
    checks = []
    for scenario in (x['name'] for x in plan['stress_scenarios']):
        base = gpd.read_file(parent / 'assembled' / scenario / 'guarded_overlap.gpkg')
        folder = output / 'variants' / scenario / 'guarded_overlap_native_regularized'
        final = gpd.read_file(folder / 'buildings.gpkg')
        events = pd.read_csv(folder / 'decisions.csv', low_memory=False)
        eligible = set(native_regularization_eligible(base, native))
        if (set(events.building_id.astype(str)) != eligible
                or events.building_id.astype(str).duplicated().any()):
            raise AssertionError('Supplement eligible identity/context coverage is incomplete')
        indexed = base.set_index(base.building_id.astype(str))
        for event in events.itertuples():
            row = indexed.loc[str(event.building_id)]
            expected_tile = row.source_tile if row.source == 'DL' else row.owner_tile_id
            if event.run_tile != expected_tile or expected_tile not in plan['tiles']:
                raise AssertionError('Supplement used an incorrect native evidence context')
        if (list(base.building_id) != list(final.building_id)
                or list(base.source) != list(final.source)
                or list(base.owner_tile_id) != list(final.owner_tile_id)):
            raise AssertionError('Supplement export identity metadata differs')
        checks.append({'scenario': scenario, 'eligible_n': len(eligible),
                       'exact_context_coverage': True, 'ids_source_owner_preserved': True,
                       'decisions': events.reason.value_counts().to_dict()})
    base = gpd.read_file(parent / 'assembled/full/guarded_overlap.gpkg')
    proposal = base.copy().set_index(base.building_id.astype(str))
    import pyogrio
    for tile in plan['tiles']:
        source = output / 'variants/tile_proposals' / tile / 'proposals.gpkg'
        if 'osm_legacy_control' in set(pyogrio.list_layers(source)[:, 0]):
            proposal = merge_supplement_rows(proposal, gpd.read_file(source, layer='osm_legacy_control'), native_only=False)
    config = job_configuration(plan, parent, 'full', 'guarded_overlap', plan['tiles'][0])
    append = gpd.read_file(parent / 'inputs/full/append.gpkg')
    events = []
    corrected = preserve_native_stage(append, proposal.reset_index(drop=True), stage='regional_assembly',
        diagnostics=events, overlap_tolerance_m2=config['acm'].get('overlap_tolerance_m2', 0.0))
    folder = output / 'variants/full/guarded_overlap_osm_legacy_regularization'
    observed = gpd.read_file(folder / 'buildings.gpkg')
    if (list(observed.building_id) != list(corrected.building_id)
            or any(a.wkb_hex != b.wkb_hex for a, b in zip(observed.geometry, corrected.geometry))):
        raise AssertionError('Metadata reconciliation changed a measured geometry')
    # Derived outputs in this active supplement are finalized here. Its parent
    # v2 result directory and all historical vectors remain strictly read-only.
    write_native_gpkg(corrected, folder / 'buildings.gpkg')
    metadata_fields = sorted(set(corrected.columns) - {'geometry'})
    write_json(target, {'status': 'pass', 'phase': 'development', 'formal_tiles_executed': 0,
        'native_scenarios': checks, 'osm_control_metadata_reconciled': True,
        'osm_control_reconciled_fields': metadata_fields,
        'osm_control_export_geometry_exactly_unchanged': True,
        'all_reported_metric_values_unchanged': True, 'user_final_configuration_pending': True})


REGISTRATION_GUARD_MODES = ('restore_object', 'restore_pair', 'restore_partial')


def load_registration_guard(path):
    protocol = json.loads(Path(path).read_text(encoding='utf8'))
    if (protocol.get('protocol_id') != 'gamof-registration-guard-development-v1'
            or protocol.get('phase') != 'development' or protocol.get('region') != 'Brooklyn'
            or protocol.get('allow_formal_execution') is not False
            or protocol.get('incumbent') != 'guarded_overlap'
            or protocol.get('candidate_configurations') != ['guarded_overlap', *REGISTRATION_GUARD_MODES]
            or protocol.get('new_variant_limit') != 3
            or set(protocol.get('variants', {})) != set(REGISTRATION_GUARD_MODES)
            or protocol.get('common_design', {}).get('consensus_enabled') is not True
            or protocol.get('selection', {}).get('formal_execution_authorized') is not False):
        raise ValueError('Only the preregistered three-mechanism development protocol is allowed')
    plan, metadata = load_protocol(ROOT / protocol['parent_protocol'])
    parent = (ROOT / protocol['parent_results']).resolve()
    if parent != (ROOT / plan['output_root']).resolve():
        raise ValueError('Registration guard parent differs from the completed development protocol')
    output = require_output_path(ROOT / protocol['output_root'], inputs=[parent], allow_existing=True)
    if output == parent or output.is_relative_to(parent) or parent.is_relative_to(output):
        raise ValueError('Registration guard output must be separate from its parent')
    return protocol, plan, metadata, parent, output


def consensus_snapshot_geometries(diagnostics):
    """Repeated identical native snapshots are valid; ambiguity is an error."""
    if 'consensus_geometry_wkb' not in diagnostics:
        raise ValueError('Parent diagnostics have no saved consensus geometry')
    snapshots = diagnostics.loc[diagnostics.stage.eq('consensus') &
        diagnostics.consensus_geometry_wkb.notna(), ['building_id', 'consensus_geometry_wkb']]
    if snapshots.groupby('building_id').consensus_geometry_wkb.nunique().gt(1).any():
        raise AssertionError('Conflicting consensus snapshots')
    return snapshots.drop_duplicates('building_id').set_index('building_id').consensus_geometry_wkb.to_dict()


def registration_replay_inputs(parent, scenario, tile, dsm, config):
    """Reconstruct B/P/S and require the original collision decisions exactly."""
    from shapely import from_wkb
    from Code.reconstruction import estimate_roofs_checked
    source = completed_job_folder(parent, scenario, 'guarded', tile) / 'pipeline'
    initial = gpd.read_file(source / 'stages.gpkg', layer='initial_roofs')
    safe = gpd.read_file(source / 'stages.gpkg', layer='registered')
    parent_diagnostics = pd.read_csv(source / 'diagnostics.csv', low_memory=False)
    snapshots = consensus_snapshot_geometries(parent_diagnostics)
    original = initial.set_index('building_id')
    proposals = safe.copy()
    for index, row in proposals.iterrows():
        proposals.at[index, 'geometry'] = (from_wkb(snapshots[row.building_id])
            if row.building_id in snapshots else original.loc[row.building_id].geometry)
    proposals, _ = estimate_roofs_checked(proposals, dsm, previous=initial, skip_unsupported=True,
        diagnostics=[], stage='registered_roofs', cache={},
        drop_threshold_m=config['height'].get('consistency_drop_m', 2.0),
        preserve_existing_on_support_failure=config['height'].get('preserve_existing_on_support_failure', False),
        preserve_all_on_support_failure=True, **config['height']['roof'])
    replay_events = []
    replayed = preserve_native_stage(initial, proposals, stage='registered', diagnostics=replay_events,
        overlap_tolerance_m2=config['acm'].get('overlap_tolerance_m2', 0.0))
    assert_same_identity_geometry(safe, replayed)
    expected = parent_diagnostics.loc[parent_diagnostics.stage.eq('registered') &
        parent_diagnostics.reason.eq('new_neighbor_collision_restored_previous')]
    def conflicts(value):
        return list(ast.literal_eval(value)) if isinstance(value, str) else list(value)
    expected_events = [(str(row.building_id), conflicts(row.conflicting_ids)) for row in expected.itertuples()]
    observed_events = [(str(row['building_id']), list(row['conflicting_ids'])) for row in replay_events
                       if row['reason'] == 'new_neighbor_collision_restored_previous']
    if expected_events != observed_events:
        raise AssertionError('Registered collision event sequence or neighbors differ')
    eligible = {str(uid) for uid in expected.building_id}
    safe_by_id, proposal_by_id = (frame.set_index('building_id') for frame in (safe, proposals))
    eligible = {uid for uid in eligible if original.loc[uid].source == 'OSM'
        and safe_by_id.loc[uid].geometry.wkb_hex == original.loc[uid].geometry.wkb_hex
        and proposal_by_id.loc[uid].geometry.wkb_hex != original.loc[uid].geometry.wkb_hex}
    return initial, proposals, safe, parent_diagnostics, eligible, replay_events


def check_recovery_invariants(initial, safe, recovered, eligible, diagnostics, tolerance):
    """Independently verify the helper's immutable state and collision rules."""
    validate_buildings(recovered)
    a, b, c = (frame.set_index(frame.building_id.astype(str)) for frame in (initial, safe, recovered))
    if (any(frame.index.duplicated().any() for frame in (a, b, c))
            or set(a.index) != set(b.index) or set(a.index) != set(c.index)):
        raise AssertionError('Registration recovery changed identities')
    accepted = {str(row['building_id']) for row in diagnostics
                if row.get('stage') == 'registration_recovery' and
                row.get('reason') in {'accepted_object', 'accepted_pair', 'accepted_partial'}}
    changed = set()
    for uid in a.index:
        for key in ('source', 'owner_tile_id', 'source_tile'):
            if key not in b:
                continue
            left, right = b.at[uid, key], c.at[uid, key]
            if not (pd.isna(left) and pd.isna(right)) and (pd.isna(left) or pd.isna(right) or left != right):
                raise AssertionError(f'Recovery changed identity metadata: {uid}/{key}')
        if c.loc[uid].geometry.wkb_hex != b.loc[uid].geometry.wkb_hex:
            changed.add(uid)
            if (uid not in eligible or uid not in accepted or b.loc[uid].source != 'OSM'
                    or b.loc[uid].geometry.wkb_hex != a.loc[uid].geometry.wkb_hex):
                raise AssertionError(f'Recovery changed a protected or rejected geometry: {uid}')
    if not accepted <= eligible or changed != accepted:
        raise AssertionError('Accepted recovery events do not match actual changed identities')
    for position, row in enumerate(recovered.itertuples()):
        for other in recovered.sindex.query(row.geometry, predicate='intersects'):
            if other <= position:
                continue
            neighbour = recovered.iloc[other]
            increase = row.geometry.intersection(neighbour.geometry).area - a.loc[str(row.building_id)].geometry.intersection(
                a.loc[str(neighbour.building_id)].geometry).area
            if increase > tolerance:
                raise AssertionError('Recovery introduced a conflict relative to immutable initial geometry')
    return {'status': 'pass', 'changed_n': len(changed), 'eligible_n': len(eligible),
        'changed_ids': sorted(changed), 'safe_updates_preserved': True, 'native_geometry_preserved': True,
        'last_valid_fallback_preserved': True, 'no_new_conflicts': True, 'consensus_enabled': True}


def require_registration_replay(plan, output):
    path = output / 'replay_complete.json'
    if not path.is_file():
        raise ValueError('All 174 unchanged baseline replays must pass before any recovery mechanism')
    barrier = json.loads(path.read_text(encoding='utf8'))
    if (barrier.get('status') != 'pass' or barrier.get('tile_scenario_checks_n') != 174
            or len(plan['tiles']) != 29 or len(plan['stress_scenarios']) != 6):
        raise ValueError('All 174 unchanged baseline replays must pass before any recovery mechanism')
    records = []
    for scenario in (item['name'] for item in plan['stress_scenarios']):
        for tile in plan['tiles']:
            folder = completed_job_folder(output, scenario, 'guarded_overlap', tile)
            if folder is None:
                raise ValueError('Missing exact baseline replay')
            check = json.loads((folder / 'replay_check.json').read_text(encoding='utf8'))
            if (check.get('status') != 'pass' or check.get('saved_output_exact') is not True
                    or check.get('tile') != tile or check.get('scenario') != scenario):
                raise ValueError('Baseline replay is not exact')
            records.append(check)
    return records


def execute_registration_guard_job(protocol_path, scenario, method, tile, *, final_round=False):
    loader = load_final_round if final_round else load_registration_guard
    protocol, plan, _, parent, output = loader(protocol_path)
    if (tile not in plan['tiles'] or scenario not in {item['name'] for item in plan['stress_scenarios']}
            or method not in {'guarded_overlap', *REGISTRATION_GUARD_MODES}):
        raise ValueError('Job outside the fixed registration guard development protocol')
    if method != 'guarded_overlap':
        require_registration_replay(plan, output)
    if completed_job_folder(output, scenario, method, tile) is not None:
        raise FileExistsError('Completed registration guard output is read-only')
    source = completed_job_folder(parent, scenario, 'guarded_overlap', tile)
    if source is None:
        raise ValueError('Completed incumbent source is required')
    config = json.loads((source / 'configuration.json').read_text(encoding='utf8'))
    if (not config['alignment']['use_consensus'] or not config['native_safety']['enabled']
            or not config['alignment']['geometry_update_existing_only']
            or not config['acm']['deformation_existing_only'] or config['acm']['regularization_enabled']
            or config['alignment']['workers'] != 2 or config['acm']['workers'] != 1):
        raise ValueError('Source config is outside the unchanged guarded_overlap design')
    folder = output / 'tiles' / scenario / method / tile
    if folder.exists():
        attempts = [folder, *sorted(folder.glob('attempt_*'))]
        if any(not (p / 'status.json').is_file() or json.loads((p / 'status.json').read_text(encoding='utf8')).get('state') != 'failed'
               for p in attempts):
            raise ValueError('Unfinished registration guard output requires inspection')
        folder = folder / f'attempt_{len(attempts) + 1:02d}'
    folder.mkdir(parents=True)
    write_json(folder / 'status.json', {'state': 'running', 'phase': 'development', 'tile': tile,
                                      'scenario': scenario, 'method': method})
    from Code.refinement import refine_buildings
    from Code.reconstruction import estimate_roofs_checked
    write_json(folder / 'configuration.json', config)
    pipeline = folder / 'pipeline'
    pipeline.mkdir()
    started, diagnostics, runtime = time.monotonic(), [], []
    try:
        with supplement_context(config) as (dsm, gradient, project):
            before = time.monotonic()
            initial, proposals, safe, parent_diagnostics, eligible, replay_events = registration_replay_inputs(
                parent, scenario, tile, dsm, config)
            runtime.append({'stage': 'reconstruct_registered', 'seconds': time.monotonic() - before})
            current = safe.copy()
            recovery_events = []
            if method != 'guarded_overlap':
                from Code.alignment import recover_registered_proposals
                before = time.monotonic()
                current = recover_registered_proposals(initial, safe, proposals, dsm, gradient, project,
                    config=config, mode=method, eligible_ids=eligible, parent_diagnostics=parent_diagnostics,
                    diagnostics=recovery_events)
                runtime.append({'stage': 'registration_recovery', 'seconds': time.monotonic() - before})
            checks = check_recovery_invariants(initial, safe, current, eligible, recovery_events,
                config['acm'].get('overlap_tolerance_m2', 0.0))
            diagnostics.extend(recovery_events)
            before = time.monotonic()
            current, roof_rollbacks = estimate_roofs_checked(current, dsm, previous=safe, skip_unsupported=True,
                diagnostics=diagnostics, stage='registered_roofs', cache={},
                drop_threshold_m=config['height'].get('consistency_drop_m', 2.0),
                preserve_existing_on_support_failure=config['height'].get('preserve_existing_on_support_failure', False),
                preserve_all_on_support_failure=True, **config['height']['roof'])
            # The reference remains B, rather than accumulating tolerance over S.
            current = preserve_native_stage(initial, current, stage='registered', diagnostics=diagnostics,
                overlap_tolerance_m2=config['acm'].get('overlap_tolerance_m2', 0.0))
            runtime.append({'stage': 'registered_roofs', 'seconds': time.monotonic() - before})
            registered = current.copy()
            if method == 'guarded_overlap':
                assert_same_identity_geometry(gpd.read_file(source / 'pipeline/stages.gpkg', layer='registered'), registered)
            before = time.monotonic()
            final = refine_buildings(registered.copy(), dsm, gradient, project, config=config['acm'],
                skip_unsupported=True, diagnostics=diagnostics, registration_config=config['alignment'])
            final, refinement_rollbacks = estimate_roofs_checked(final, dsm, previous=registered,
                skip_unsupported=True, diagnostics=diagnostics, stage='refined_roofs', cache={},
                drop_threshold_m=config['height'].get('consistency_drop_m', 2.0),
                preserve_existing_on_support_failure=config['height'].get('preserve_existing_on_support_failure', False),
                preserve_all_on_support_failure=True, **config['height']['roof'])
            final = preserve_native_stage(registered, final, stage='refined', diagnostics=diagnostics,
                overlap_tolerance_m2=config['acm'].get('overlap_tolerance_m2', 0.0))
            runtime.append({'stage': 'refined', 'seconds': time.monotonic() - before})
        if method == 'guarded_overlap':
            assert_same_identity_geometry(gpd.read_file(source / 'pipeline/buildings.gpkg'), final)
            write_json(folder / 'replay_check.json', {'status': 'pass', 'tile': tile, 'scenario': scenario,
                'registered_geometry_and_collision_events_exact': True, 'saved_output_exact': True,
                'original_owner_preserved': True, 'source': str(source), 'objects_n': len(final)})
        completed = gpd.read_file(source / 'pipeline/stages.gpkg', layer='completed')
        for layer, frame in [('completed', completed), ('initial_roofs', initial), ('registered', registered),
                             ('refined', final), ('export', final)]:
            write_native_gpkg(frame, pipeline / 'stages.gpkg', layer=layer)
        write_native_gpkg(final, pipeline / 'buildings.gpkg')
        pd.DataFrame(diagnostics, columns=None if diagnostics else ['building_id', 'stage', 'reason']).to_csv(
            pipeline / 'diagnostics.csv', index=False)
        pd.DataFrame(runtime).to_csv(pipeline / 'runtime.csv', index=False)
        write_json(folder / 'recovery_invariants.json', checks)
        write_json(pipeline / 'run.json', {'status': 'success', 'phase': 'development', 'config': config,
            'runtime_seconds': time.monotonic() - started, 'neural_inference': False,
            'rigid_search_rerun': False, 'registration_mode': method, 'registration_source': str(source),
            'registered_height_rollbacks_n': roof_rollbacks, 'refined_height_rollbacks_n': refinement_rollbacks,
            'reconstruction_collision_events_n': len(replay_events)})
        write_json(folder / 'status.json', {'state': 'complete', 'phase': 'development', 'tile': tile,
            'scenario': scenario, 'method': method, 'objects_n': len(final), 'formal_tiles_executed': 0})
    except Exception as error:
        write_json(folder / 'status.json', {'state': 'failed', 'error': repr(error), 'phase': 'development',
            'tile': tile, 'scenario': scenario, 'method': method})
        raise


def run_registration_guard(protocol_path, workers, job=None, replay_only=False):
    protocol, plan, _, parent, output = load_registration_guard(protocol_path)
    if job:
        return execute_registration_guard_job(protocol_path, *job)
    if not 1 <= workers <= 12:
        raise ValueError('Use 1 to 12 jobs with unchanged parent two/one worker settings')
    if (output / 'execution_complete.json').exists():
        raise FileExistsError('Completed finite development batch is read-only')
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / 'protocol.json'
    if frozen.exists() and json.loads(frozen.read_text(encoding='utf8')) != protocol:
        raise ValueError('Existing registration guard output uses a different protocol')
    if not frozen.exists():
        write_json(frozen, protocol)
    scenarios = [item['name'] for item in plan['stress_scenarios']]
    controls = [(scenario, 'guarded_overlap', tile) for scenario in scenarios for tile in plan['tiles']]
    run_jobs(plan, output, Path(protocol_path).resolve(), controls, workers,
             protocol_option='--registration-guard-protocol')
    checks = []
    for scenario, method, tile in controls:
        folder = completed_job_folder(output, scenario, method, tile)
        check = json.loads((folder / 'replay_check.json').read_text(encoding='utf8'))
        if check.get('status') != 'pass' or check.get('saved_output_exact') is not True:
            raise AssertionError('A baseline replay failed before new mechanisms')
        checks.append(check)
    pd.DataFrame(checks).to_csv(output / 'replay_checks.csv', index=False)
    write_json(output / 'replay_complete.json', {'status': 'pass', 'phase': 'development',
        'tile_scenario_checks_n': len(checks), 'formal_tiles_executed': 0, 'no_new_mechanism_executed': True})
    require_registration_replay(plan, output)
    for scenario in scenarios:
        assemble(plan, output, scenario, 'guarded_overlap', inputs_root=parent / 'inputs')
        assert_same_identity_geometry(gpd.read_file(parent / 'assembled' / scenario / 'guarded_overlap.gpkg'),
            gpd.read_file(output / 'assembled' / scenario / 'guarded_overlap.gpkg'))
    if replay_only:
        return
    jobs = [(scenario, method, tile) for scenario in scenarios for method in REGISTRATION_GUARD_MODES for tile in plan['tiles']]
    run_jobs(plan, output, Path(protocol_path).resolve(), jobs, workers,
             protocol_option='--registration-guard-protocol')
    for scenario in scenarios:
        for method in ('guarded_overlap', *REGISTRATION_GUARD_MODES):
            assemble(plan, output, scenario, method, inputs_root=parent / 'inputs')
            target = output / 'assembled' / scenario / (method + '.invariants.json')
            data = json.loads(target.read_text(encoding='utf8'))
            leaves = [json.loads((completed_job_folder(output, scenario, method, tile) /
                'recovery_invariants.json').read_text(encoding='utf8')) for tile in plan['tiles']]
            data['registration_guard'] = {'protocol_id': protocol['protocol_id'], 'mode': method,
                'baseline_replay_status': 'pass', 'consensus_enabled': True,
                **{key: all(item.get(key) is True for item in leaves) for key in
                   ('safe_updates_preserved', 'last_valid_fallback_preserved', 'no_new_conflicts')}}
            write_json(target, data)
    write_json(output / 'execution_complete.json', {'status': 'pass', 'phase': 'development',
        'baseline_tile_jobs_n': len(controls), 'new_mechanism_tile_jobs_n': len(jobs),
        'formal_tiles_executed': 0, 'neural_inference': False, 'rigid_search_rerun': False,
        'automatic_extra_variants': False, 'final_configuration_requires_user_confirmation': True})


def load_final_round(path):
    """One finite, explicitly authorized development round, never formal tiles."""
    protocol = json.loads(Path(path).read_text(encoding='utf8'))
    variants = protocol.get('variants', {})
    if (protocol.get('protocol_id') != 'gamof-final-development-round-v1'
            or protocol.get('phase') != 'development'
            or protocol.get('region') != 'Brooklyn'
            or protocol.get('allow_formal_execution') is not False
            or protocol.get('incumbent') != 'guarded_overlap'
            or protocol.get('new_variant_limit') != 2
            or not 1 <= len(variants) <= 2
            or protocol.get('candidate_configurations') != ['guarded_overlap', *variants]
            or protocol.get('common_design', {}).get('consensus_enabled') is not True
            or protocol.get('selection', {}).get('formal_execution_authorized') is not False
            or protocol.get('selection', {}).get('lock_after_this_round') is not True):
        raise ValueError('Only the single preregistered final development round is allowed')
    for name, variant in variants.items():
        if (name not in {'single_prior_evidence', 'roof_ring_score', 'roof_ring_evidence'}
                or set(variant) != {'relax_single_prior_geometry', 'roof_ring_score', 'rule'}
                or type(variant['relax_single_prior_geometry']) is not bool
                or type(variant['roof_ring_score']) is not bool):
            raise ValueError('Variant differs from the declared finite mechanisms')
        if variant['relax_single_prior_geometry'] and not protocol.get('admission_diagnostic', {}).get('qualifies'):
            raise ValueError('Admission relaxation requires its prior paired diagnostic to qualify')
        expected = {'single_prior_evidence': (True, False), 'roof_ring_score': (False, True),
                    'roof_ring_evidence': (True, True)}[name]
        if (variant['relax_single_prior_geometry'], variant['roof_ring_score']) != expected:
            raise ValueError('Variant name and scientific switches disagree')
    if sum(v['roof_ring_score'] for v in variants.values()) != 1:
        raise ValueError('Exactly one fixed roof-ring scoring variant is permitted')
    expected_names = ({'single_prior_evidence', 'roof_ring_evidence'}
                      if protocol.get('admission_diagnostic', {}).get('qualifies') else {'roof_ring_score'})
    if set(variants) != expected_names:
        raise ValueError('The finite candidate set differs from the preregistered conditional design')
    if protocol.get('roof_ring_scoring') != {'enabled': True, 'buffer_m': 5.0,
            'quantile': .9, 'erosion_m': .5, 'weight': 20.0}:
        raise ValueError('The inherited fixed roof-ring parameters cannot change')
    plan, metadata = load_protocol(ROOT / protocol['parent_protocol'])
    parent = (ROOT / protocol['parent_results']).resolve()
    if parent != (ROOT / plan['output_root']).resolve():
        raise ValueError('Final round requires the unchanged completed parent')
    output = require_output_path(ROOT / protocol['output_root'], inputs=[parent], allow_existing=True)
    if output == parent or output.is_relative_to(parent) or parent.is_relative_to(output):
        raise ValueError('Final output must be separate from its immutable parent')
    frozen = output / 'protocol.json'
    if frozen.exists() and json.loads(frozen.read_text(encoding='utf8')) != protocol:
        raise ValueError('The preregistered final protocol cannot change during execution')
    return protocol, plan, metadata, parent, output


def final_job_configuration(protocol, plan, parent, scenario, method, tile):
    """Reuse fixed inputs and ACM; rerun registration only for the new scorer."""
    source = completed_job_folder(parent, scenario, 'guarded_overlap', tile)
    if source is None:
        raise ValueError('Completed incumbent configuration required')
    config = json.loads((source / 'configuration.json').read_text(encoding='utf8'))
    variant = protocol['variants'][method]
    if (config['alignment'].get('use_consensus') is not True
            or config['acm'].get('deformation_enabled') is not True
            or config['acm'].get('regularization_enabled') is not False):
        raise ValueError('Consensus, existing ACM and disabled regularization must remain unchanged')
    if variant['relax_single_prior_geometry']:
        decisions = pd.read_csv(parent / 'inputs' / scenario / 'candidate_decisions.csv', dtype=str).set_index('candidate_uid')
        for uid, candidates in config['acm']['native_instance_alternatives'].items():
            for candidate in candidates:
                row = decisions.loc[candidate['candidate_uid']]
                if (row.action != 'single_prior_alternative' or row.overlapping_prior_ids != str(uid)):
                    raise ValueError('Alternative is not an unambiguous original-global-prior conflict')
                candidate['prior_overlap_count'] = 1
        config['acm']['native_alternative_geometry_policy'] = 'evidence_only_single_prior'
    if variant['roof_ring_score']:
        config['alignment']['roof_ring_contrast'] = dict(protocol['roof_ring_scoring'])
        config['experiment'].pop('registration_reuse', None)
    config['experiment'].update(experiment_id=protocol['protocol_id'], mechanism_variant=method,
                                phase='development', scenario=scenario)
    return config


def execute_final_job(protocol_path, scenario, method, tile):
    protocol, plan, _, parent, output = load_final_round(protocol_path)
    if (output / 'execution_complete.json').exists():
        raise FileExistsError('Final batch is closed; no further jobs or variants are permitted')
    if method == 'guarded_overlap':
        return execute_registration_guard_job(protocol_path, scenario, method, tile, final_round=True)
    if (tile not in plan['tiles'] or scenario not in {s['name'] for s in plan['stress_scenarios']}
            or method not in protocol['variants']):
        raise ValueError('Job outside the preregistered final development round')
    require_registration_replay(plan, output)
    if completed_job_folder(output, scenario, method, tile) is not None:
        raise FileExistsError('Completed final development output is read-only')
    folder = output / 'tiles' / scenario / method / tile
    if folder.exists():
        attempts = [folder, *sorted(folder.glob('attempt_*'))]
        if any(not (p / 'status.json').is_file() or json.loads((p / 'status.json').read_text(encoding='utf8')).get('state') != 'failed' for p in attempts):
            raise ValueError('Unfinished final output requires inspection')
        folder = folder / f'attempt_{len(attempts) + 1:02d}'
    folder.mkdir(parents=True)
    write_json(folder / 'status.json', {'state': 'running', 'phase': 'development'})
    try:
        config = final_job_configuration(protocol, plan, parent, scenario, method, tile)
        write_json(folder / 'configuration.json', config)
        final = run(config, folder / 'pipeline')
        write_json(folder / 'status.json', {'state': 'complete', 'tile': tile, 'scenario': scenario,
            'method': method, 'objects_n': len(final), 'phase': 'development', 'formal_tiles_executed': 0})
    except Exception as error:
        write_json(folder / 'status.json', {'state': 'failed', 'error': repr(error), 'phase': 'development'})
        raise


def run_final_round(protocol_path, workers, job=None, replay_only=False):
    protocol, plan, _, parent, output = load_final_round(protocol_path)
    if job:
        return execute_final_job(protocol_path, *job)
    if not 1 <= workers <= 12:
        raise ValueError('Use 1 to 12 jobs with unchanged two/one worker settings')
    if (output / 'execution_complete.json').exists():
        raise FileExistsError('Completed final round is read-only; no more variants are permitted')
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / 'protocol.json'
    if frozen.exists() and json.loads(frozen.read_text(encoding='utf8')) != protocol:
        raise ValueError('The preregistered final protocol cannot change during execution')
    if not frozen.exists():
        write_json(frozen, protocol)
    scenarios = [s['name'] for s in plan['stress_scenarios']]
    controls = [(s, 'guarded_overlap', t) for s in scenarios for t in plan['tiles']]
    run_jobs(plan, output, Path(protocol_path).resolve(), controls, workers, protocol_option='--final-round-protocol')
    checks = [json.loads((completed_job_folder(output, s, m, t) / 'replay_check.json').read_text(encoding='utf8')) for s, m, t in controls]
    if any(c.get('status') != 'pass' or c.get('saved_output_exact') is not True for c in checks):
        raise AssertionError('All unchanged baseline replays must be exact')
    pd.DataFrame(checks).to_csv(output / 'replay_checks.csv', index=False)
    write_json(output / 'replay_complete.json', {'status': 'pass', 'phase': 'development',
        'tile_scenario_checks_n': len(checks), 'formal_tiles_executed': 0})
    require_registration_replay(plan, output)
    for scenario in scenarios:
        assemble(plan, output, scenario, 'guarded_overlap', inputs_root=parent / 'inputs')
        assert_same_identity_geometry(gpd.read_file(parent / 'assembled' / scenario / 'guarded_overlap.gpkg'),
            gpd.read_file(output / 'assembled' / scenario / 'guarded_overlap.gpkg'))
    if replay_only:
        return
    jobs = [(s, m, t) for s in scenarios for m in protocol['variants'] for t in plan['tiles']]
    run_jobs(plan, output, Path(protocol_path).resolve(), jobs, workers, protocol_option='--final-round-protocol')
    for scenario in scenarios:
        for method in protocol['variants']:
            assemble(plan, output, scenario, method, inputs_root=parent / 'inputs')
            target = output / 'assembled' / scenario / (method + '.invariants.json')
            data = json.loads(target.read_text(encoding='utf8'))
            data['final_round'] = {'protocol_id': protocol['protocol_id'], 'mode': method,
                'baseline_replay_status': 'pass', 'consensus_enabled': True,
                'existing_acm_unchanged': True, 'new_nonrigid_module': False,
                'candidate_validation_filter': False, 'method_level_merge': False,
                'last_valid_fallback_enabled': True}
            write_json(target, data)
    write_json(output / 'execution_complete.json', {'status': 'pass', 'phase': 'development',
        'baseline_tile_jobs_n': len(controls), 'new_mechanism_tile_jobs_n': len(jobs),
        'formal_tiles_executed': 0, 'neural_inference': False,
        'rigid_search_rerun': True, 'automatic_extra_variants': False,
        'lock_after_this_round': True, 'final_configuration_requires_user_confirmation': False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'configs/sam3_backbone/development_v2.json')
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--job', nargs=3, metavar=('SCENARIO', 'METHOD', 'TILE'))
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--selected-consensus-ablation', action='store_true')
    parser.add_argument('--supplement-protocol', type=Path)
    parser.add_argument('--supplement-tile')
    parser.add_argument('--supplement-validate', action='store_true')
    parser.add_argument('--registration-guard-protocol', type=Path)
    parser.add_argument('--registration-guard-replay-only', action='store_true')
    parser.add_argument('--final-round-protocol', type=Path)
    parser.add_argument('--final-round-replay-only', action='store_true')
    args = parser.parse_args()
    if args.final_round_protocol:
        run_final_round(args.final_round_protocol, args.workers, args.job, args.final_round_replay_only)
        return
    if args.registration_guard_protocol:
        run_registration_guard(args.registration_guard_protocol, args.workers, args.job,
                               args.registration_guard_replay_only)
        return
    if args.supplement_protocol:
        if args.supplement_validate:
            validate_supplement(args.supplement_protocol)
        else:
            run_supplement(args.supplement_protocol, args.workers, args.supplement_tile)
        return
    plan, metadata = load_protocol(args.protocol)
    output = require_output_path(args.output_root or ROOT / plan['output_root'], allow_existing=True)
    if output != (ROOT / plan['output_root']).resolve():
        raise ValueError('Output root must equal the predeclared development output root')
    scenarios = [s['name'] for s in plan['stress_scenarios']]
    allowed_methods = set(plan['candidate_configurations']) | set(plan['ablations_full_prior_only'])
    if args.job:
        scenario, method, tile = args.job
        if method == 'selected_no_consensus' and scenario == 'full':
            selected_configuration(output)
            allowed_methods.add(method)
        if (scenario not in scenarios or method not in allowed_methods or tile not in plan['tiles']
            or (method in plan['ablations_full_prior_only'] and scenario != 'full')):
            raise ValueError('Job outside the predeclared development protocol')
        execute_job(plan, output, scenario, method, tile)
        return
    if not 1 <= args.workers <= 16:
        raise ValueError('Use 1 to 16 tile jobs, with two registration and one refinement workers each')
    if args.selected_consensus_ablation:
        validate_selected_consensus(plan, output, args.protocol.resolve(), args.workers)
        return
    if (output / 'completed.json').exists():
        raise FileExistsError('Completed scientific output is read-only; choose a new version')
    output.mkdir(parents=True, exist_ok=True)
    prepare(plan, metadata, output)
    if args.prepare_only:
        return
    # Registration is shared only between scientifically identical stages.
    # Alternative and no-contour routes verify source config/initial geometry.
    parent_jobs = [(s, 'guarded', t) for s in scenarios for t in plan['tiles']]
    run_jobs(plan, output, args.protocol.resolve(), parent_jobs, args.workers)
    child_jobs = [(s, 'guarded_overlap', t) for s in scenarios for t in plan['tiles']]
    child_jobs += [('full', method, t) for method in plan['ablations_full_prior_only'] for t in plan['tiles']]
    run_jobs(plan, output, args.protocol.resolve(), child_jobs, args.workers)
    for scenario in scenarios:
        for method in plan['candidate_configurations']:
            assemble(plan, output, scenario, method)
    for method in plan['ablations_full_prior_only']:
        assemble(plan, output, 'full', method)
    write_json(output / 'execution_complete.json', {'status': 'pass', 'phase': 'development',
               'tile_jobs_n': len(parent_jobs) + len(child_jobs), 'formal_tiles_executed': 0})


if __name__ == '__main__':
    main()
