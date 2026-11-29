"""Run the locked SAM3 GAMOF formal protocol without configuration selection.

The original selected-owner prior and native cache are shared by every route.
Completed jobs are immutable; only explicitly failed attempts may be retried.
Configuration digests are authorized for this formal run, never for data files.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from Code.experiment import require_output_path
from Code.geometry import increased_overlap_pairs, validate_buildings, write_native_gpkg
from Code.pipeline import run
from Code.experiments.sam3_backbone import development_v2 as development
from Code.experiments.sam3_backbone.run_cached_tile import configuration

METHODS = ('guarded_overlap', 'no_consensus', 'no_overlap_alternative', 'no_contour_deformation',
           'no_dsm_score', 'native_boundary_descriptive', 'single_prior_evidence_descriptive')
COUNTS = {'Brooklyn': 120, 'DanDong': 22, 'GuangZhou': 11}
REUSE = {'no_overlap_alternative', 'no_contour_deformation', 'single_prior_evidence_descriptive'}
ROLES = {method: ('main' if method == 'guarded_overlap' else 'descriptive_boundary'
                  if method == 'native_boundary_descriptive' else 'descriptive_unselected'
                  if method == 'single_prior_evidence_descriptive' else 'ablation') for method in METHODS}


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def _path(value):
    # Protocol paths may be given as ${ENV_VAR} placeholders (see README).
    path = Path(os.path.expandvars(str(value)))
    return path if path.is_absolute() else ROOT / path


def _canonical(value):
    if isinstance(value, dict):
        return {str(key): _canonical(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, str):
        text = value.replace('\\', '/')
        root = str(ROOT.resolve()).replace('\\', '/')
        text = text.replace(root, '<PROJECT_ROOT>')
        # Retry location is operational; the scientific registered parent is
        # the same immutable successful job in either the base or an attempt.
        return re.sub(r'/attempt_\d+(?=/|$)', '', text)
    return value


def configuration_fingerprint(config):
    payload = json.dumps(_canonical(config), sort_keys=True, ensure_ascii=False,
                         separators=(',', ':'), allow_nan=False).encode('utf8')
    return hashlib.sha256(payload).hexdigest()


def validate_protocol(plan, metadata):
    if (plan.get('phase') != 'formal' or plan.get('allow_formal_execution') is not True
            or plan.get('automatic_configuration_selection') is not False
            or plan.get('locked_configuration') != 'guarded_overlap'):
        raise ValueError('Only the explicitly authorized locked formal protocol is supported')
    if tuple(plan.get('methods', ())) != METHODS:
        raise ValueError('Formal methods differ from the fixed main/ablation/descriptive routes')
    expected = metadata.loc[metadata.split.astype(str).ne('brooklyn_dev')]
    if (len(expected) != 153 or metadata.tile_id.duplicated().any()
            or set(plan.get('tiles', [])) != set(expected.tile_id.astype(str))
            or len(plan.get('tiles', [])) != 153):
        raise ValueError('Formal execution requires exactly the original 153 nondevelopment tiles')
    regions = plan.get('regions', {})
    if set(regions) != set(COUNTS):
        raise ValueError('Formal regions differ from the original three regions')
    for region, count in COUNTS.items():
        wanted = set(expected.loc[expected.region.eq(region), 'tile_id'].astype(str))
        if len(regions[region]) != count or set(regions[region]) != wanted:
            raise ValueError(f'Formal original region population differs: {region}')
    if plan.get('mapping_policy') != 'coherent_roof_fallback_v1':
        raise ValueError('The locked native mapping policy cannot change')
    for field in ('protocol_id', 'cache_root', 'registry_root', 'output_root', 'lock_source_configuration'):
        if not plan.get(field):
            raise ValueError(f'Missing formal protocol field: {field}')
    return plan


def load_protocol(path):
    plan = _read(path)
    metadata = pd.read_csv(ROOT / 'Dataset/metadata.csv')
    validate_protocol(plan, metadata)
    output = require_output_path(_path(plan['output_root']), inputs=[ROOT / 'Dataset', ROOT / 'models'],
                                 allow_existing=True)
    frozen = output / 'protocol.json'
    if frozen.exists() and _read(frozen) != plan:
        raise ValueError('The formal protocol cannot change after preparation')
    return plan, metadata, output


def _job_path(output, region, method, tile):
    return output / 'tiles' / region / method / tile


def completed_job_folder(output, region, method, tile):
    return development.completed_job_folder(output, region, method, tile)


def _scientific_sections(config):
    sections = copy.deepcopy({key: config[key] for key in ('alignment', 'acm', 'height', 'image', 'dl')})
    for key in ('native_cache', 'native_candidate_whitelist'):
        sections['dl'].pop(key, None)
    sections['acm'].pop('native_instance_alternatives', None)
    return sections


def job_configuration(plan, output, region, method, tile):
    if method not in METHODS or tile not in plan['regions'].get(region, []):
        raise ValueError('Job outside the locked formal scope')
    folder = output / 'inputs' / region
    config, metadata = configuration(tile, development.artifact(plan['cache_root']) / tile / 'cache.json',
        whitelist=folder / 'native_append_whitelist.json', mapping_policy=plan['mapping_policy'])
    if metadata['split'] == 'brooklyn_dev' or metadata['region'] != region:
        raise ValueError('Development tile or incorrect region blocked from formal execution')
    config['inputs'].update(buildings=str(folder / 'prior.gpkg'), layer='buildings')
    config['native_safety'] = {'enabled': True}
    config['experiment'].update(experiment_id=plan['protocol_id'], phase='formal', scenario=region,
        mechanism_variant=method, osm_fraction=1., deduplicate_osm=False)
    config['height']['preserve_all_on_support_failure'] = True
    config['dl']['quality_filter'].update(enabled=False, screening_enabled=False, smoothing_enabled=False,
                                          partition_overlap_enabled=False)
    config['alignment'].update(use_consensus=True, geometry_update_existing_only=True,
        native_safety={'enabled': True}, workers=2, backend='thread')
    config['acm'].update(native_safety_enabled=True, deformation_existing_only=True,
        deformation_enabled=True, regularization_enabled=False, workers=1, backend='thread')
    alternatives = _read(folder / 'alternatives.json')
    config['acm']['native_instance_alternatives'] = alternatives
    source = _read(_path(plan['lock_source_configuration']))
    if _scientific_sections(config) != _scientific_sections(source):
        raise ValueError('Main formal scientific configuration differs from the locked development implementation')
    if method == 'no_consensus':
        config['alignment']['use_consensus'] = False
    if method == 'no_dsm_score':
        config['alignment']['height_weight'] = 0.
    if method == 'no_contour_deformation':
        config['acm']['deformation_enabled'] = False
    if method == 'no_overlap_alternative':
        config['acm'].pop('native_instance_alternatives')
    if method == 'single_prior_evidence_descriptive':
        config['acm']['native_alternative_geometry_policy'] = 'evidence_only_single_prior'
        alternatives = copy.deepcopy(alternatives)
        for values in alternatives.values():
            for value in values:
                value['prior_overlap_count'] = 1
        config['acm']['native_instance_alternatives'] = alternatives
    if method in REUSE:
        parent = completed_job_folder(output, region, 'guarded_overlap', tile)
        config['experiment']['registration_reuse'] = str((parent or _job_path(
            output, region, 'guarded_overlap', tile)) / 'pipeline')
    return config


def _record_region_inputs(plan, output, region):
    folder = output / 'inputs' / region
    return {'prior_path': str(folder / 'prior.gpkg'), 'native_path': str(folder / 'common_native.gpkg'),
            'append_path': str(folder / 'append.gpkg'), 'roi_path': str(folder / 'evaluation_roi.gpkg'),
            'truth_path': str(ROOT / 'results/study_20260929/truth' / region / 'truth.gpkg'),
            'truth_layers': ['T_auto', 'T_existing', 'T_part'], 'tiles': plan['regions'][region]}


def verify_configuration_lock(plan, output, *, jobs=None):
    lock = _read(output / 'configuration_lock.json')
    if lock.get('protocol_fingerprint') != configuration_fingerprint(plan):
        raise ValueError('The frozen formal protocol fingerprint differs')
    source = configuration_fingerprint(_read(_path(plan['lock_source_configuration'])))
    if lock.get('source_configuration_fingerprint') != source:
        raise ValueError('The locked development source configuration differs')
    lockset = {key: lock[key] for key in ('protocol_fingerprint', 'source_configuration_fingerprint', 'jobs')}
    if lock.get('lockset_fingerprint') != configuration_fingerprint(lockset):
        raise ValueError('The configuration lockset is internally inconsistent')
    chosen = jobs or [(region, method, tile) for region in plan['regions']
                     for method in METHODS for tile in plan['regions'][region]]
    for region, method, tile in chosen:
        config = job_configuration(plan, output, region, method, tile)
        key = '/'.join((region, method, tile))
        if lock['jobs'].get(key) != configuration_fingerprint(config):
            raise ValueError(f'Actual formal configuration differs from the prewritten lock: {key}')
    return lock


def prepare(plan, metadata, output):
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / 'protocol.json'
    if not frozen.exists():
        development.write_json(frozen, plan)
    elif _read(frozen) != plan:
        raise ValueError('Prepared formal protocol differs')
    inputs = output / 'inputs'
    if (inputs / 'prepared.json').exists():
        verify_configuration_lock(plan, output)
        return
    if inputs.exists():
        raise FileExistsError('Incomplete formal input preparation requires inspection')
    inputs.mkdir()
    registry = development.artifact(plan['registry_root'])
    regions, counts = {}, []
    for region, tiles in plan['regions'].items():
        folder = inputs / region
        folder.mkdir()
        native = gpd.read_file(registry / 'regional' / region / 'common_native.gpkg')
        if not set(native.source_tile.astype(str)) <= set(tiles):
            raise ValueError('Native source tiles extend outside the fixed formal region population')
        prior = gpd.read_file(ROOT / 'Dataset/regions' / region / 'osm_master.gpkg').to_crs(native.crs)
        prior = prior.loc[prior.owner_tile_id.astype(str).isin(tiles)].copy()
        prior['source'], prior['building_id'] = 'OSM', prior.building_id.astype(str)
        prior = prior.sort_values('building_id').reset_index(drop=True)
        if prior.building_id.duplicated().any() or native.building_id.duplicated().any():
            raise ValueError('Formal prior/native contains repeated identities')
        coverage = gpd.GeoDataFrame(pd.concat([gpd.read_file(ROOT / 'Dataset' / row.dataset_path / 'coverage.gpkg')
            .to_crs(native.crs) for row in metadata.loc[metadata.tile_id.isin(tiles)].itertuples()], ignore_index=True),
            geometry='geometry', crs=native.crs)
        appended_ids, alternatives, decisions = development.overlap_selection(prior, native)
        added = native.loc[native.building_id.astype(str).isin(appended_ids)].copy()
        appended = gpd.GeoDataFrame(pd.concat([prior, added], ignore_index=True), geometry='geometry', crs=prior.crs)
        for name, frame in (('prior', prior), ('common_native', native), ('append', appended), ('evaluation_roi', coverage)):
            if name != 'evaluation_roi':
                validate_buildings(frame)
            write_native_gpkg(frame, folder / f'{name}.gpkg')
        decisions.to_csv(folder / 'candidate_decisions.csv', index=False)
        development.write_json(folder / 'alternatives.json', alternatives)
        development.write_json(folder / 'native_append_whitelist.json', {
            'schema_version': 'gamof-native-candidate-whitelist-v1',
            'purpose': 'Formal append against the immutable original global selected-owner prior',
            'selection_protocol': {'protocol_id': plan['protocol_id'], 'phase': 'test',
                'selected_tiles': plan['tiles'], 'truth_used': False},
            'tiles': {tile: sorted(added.loc[added.source_tile.astype(str).eq(tile), 'building_id'].astype(str))
                      for tile in plan['tiles']}})
        regions[region] = _record_region_inputs(plan, output, region)
        counts.append({'region': region, 'prior_n': len(prior), 'native_n': len(native),
                       'append_n': len(appended), 'tiles_n': len(tiles)})
    development.write_json(inputs / 'index.json', {'region_inputs': regions})
    fingerprints = {'/'.join((region, method, tile)): configuration_fingerprint(job_configuration(
        plan, output, region, method, tile)) for region in plan['regions'] for method in METHODS
        for tile in plan['regions'][region]}
    lockset = {'protocol_fingerprint': configuration_fingerprint(plan),
        'source_configuration_fingerprint': configuration_fingerprint(_read(_path(plan['lock_source_configuration']))),
        'jobs': fingerprints}
    development.write_json(output / 'configuration_lock.json', {'status': 'locked',
        'locked_configuration': 'guarded_overlap', 'algorithm': 'SHA256 canonical runtime configuration',
        'scope': 'Configuration only; no data/model/file integrity hashes',
        'canonicalization': 'sorted JSON, project-root normalization, retry-directory normalization',
        **lockset, 'lockset_fingerprint': configuration_fingerprint(lockset)})
    write_case_registry(plan, output)
    development.write_json(inputs / 'prepared.json', {'status': 'pass', 'truth_used': False,
        'regions': counts, 'locked_jobs_n': len(fingerprints), 'automatic_configuration_selection': False})


def write_case_registry(plan, output):
    rows = []
    for region in plan['regions']:
        for method in METHODS:
            target = output / 'assembled' / region / f'{method}.gpkg'
            rows.append({'region': region, 'method': method, 'role': ROLES[method],
                'vector_path': str(target), 'vector_layer': 'buildings', 'prediction_id_field': 'building_id',
                'invariants_path': str(target.with_suffix('.invariants.json')),
                'runtime_complete_path': str(output / 'regions' / region / f'{method}.complete.json'),
                'fixed_prior_identity_diagnostics': True, 'requires_invariants': True,
                'configuration_selected': method == 'guarded_overlap',
                'is_proposed_method': method == 'guarded_overlap'})
        for method, stem in (('raw_osm', 'prior'), ('append', 'append'), ('sam3_native', 'common_native')):
            rows.append({'region': region, 'method': method, 'role': 'baseline',
                'vector_path': str(output / 'inputs' / region / f'{stem}.gpkg'),
                'vector_layer': 'buildings', 'prediction_id_field': 'building_id',
                'invariants_path': '', 'runtime_complete_path': str(output / 'inputs/prepared.json'),
                'fixed_prior_identity_diagnostics': method != 'sam3_native', 'requires_invariants': False,
                'configuration_selected': False, 'is_proposed_method': False})
    target = output / 'case_registry.csv'
    added = pd.DataFrame(rows)
    if target.exists():
        old = pd.read_csv(target, keep_default_na=False)
        keys = set(zip(added.region, added.method))
        indexed = old.set_index(['region', 'method'])
        if indexed.index.duplicated().any():
            raise ValueError('Formal case registry has repeated case identities')
        for _, row in added.iterrows():
            key = (row.region, row.method)
            if key in indexed.index:
                for column in added.columns:
                    if column in ('region', 'method'):
                        continue
                    if column not in old or indexed.loc[key, column] != row[column]:
                        raise ValueError(f'Existing case registry scientific record differs: {key}/{column}')
        extra = old.loc[[key not in keys for key in zip(old.region, old.method)]]
        added = pd.concat([extra, added], ignore_index=True)
    added.to_csv(target, index=False)


@contextmanager
def _cache_read_timing():
    from Code import native_candidates
    original = native_candidates.load_native_cache
    result = {'seconds': 0., 'calls': 0}
    def measured(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            result['seconds'] += time.perf_counter() - started
            result['calls'] += 1
    native_candidates.load_native_cache = measured
    try:
        yield result
    finally:
        native_candidates.load_native_cache = original


def execute_job(plan, output, region, method, tile):
    lock = verify_configuration_lock(plan, output, jobs=[(region, method, tile)])
    config = job_configuration(plan, output, region, method, tile)
    expected = lock['jobs']['/'.join((region, method, tile))]
    complete = completed_job_folder(output, region, method, tile)
    if complete is not None:
        state = _read(complete / 'status.json')
        if (state.get('configuration_fingerprint') != expected
                or configuration_fingerprint(_read(complete / 'configuration.json')) != expected):
            raise ValueError('Completed job configuration differs from the frozen lock')
        if method == 'native_boundary_descriptive':
            if not (complete / 'proposals.gpkg').exists():
                raise ValueError('Completed boundary job is missing its proposals')
        elif (not (complete / 'pipeline/buildings.gpkg').exists()
              or not (complete / 'pipeline/run.json').exists()
              or _read(complete / 'pipeline/run.json').get('status') != 'success'):
            raise ValueError('Completed formal job is missing successful pipeline evidence')
        return {'state': 'complete', 'skipped': True}
    folder = _job_path(output, region, method, tile)
    if folder.exists():
        attempts = [folder, *sorted(folder.glob('attempt_*'))]
        if any(not (attempt / 'status.json').exists() or _read(attempt / 'status.json').get('state') != 'failed'
               for attempt in attempts):
            raise RuntimeError('Unfinished formal attempt requires inspection before retry')
        folder = folder / f'attempt_{len(attempts) + 1:02d}'
    if method in REUSE and completed_job_folder(output, region, 'guarded_overlap', tile) is None:
        raise ValueError('The completed main registration is required before a declared reuse')
    folder.mkdir(parents=True)
    development.write_json(folder / 'configuration.json', config)
    state = {'state': 'running', 'region': region, 'method': method, 'tile': tile,
             'phase': 'formal', 'configuration_fingerprint': expected}
    development.write_json(folder / 'status.json', state)
    started = time.perf_counter()
    try:
        if method == 'native_boundary_descriptive':
            final, timing = boundary_job(plan, output, config, folder, region, tile)
        else:
            with _cache_read_timing() as cache:
                final = run(config, folder / 'pipeline')
            stages = pd.read_csv(folder / 'pipeline/runtime.csv')
            seconds = dict(zip(stages.stage.astype(str), stages.seconds.astype(float)))
            timing = {'native_cache_read_s': cache['seconds'], 'native_cache_read_calls': cache['calls'],
                'native_preparation_fusion_s': seconds.get('completed'), 'registered_stage_s': seconds.get('registered'),
                'refined_stage_s': seconds.get('refined'), 'rigid_search_reused': method in REUSE,
                'registration_reused_from': config['experiment'].get('registration_reuse'),
                'neural_inference_s': None, 'neural_inference_executed': False,
                'timing_scope': 'Cache-backed geometry pipeline; registered stage includes search or declared reuse plus guards'}
        timing.update(wall_s=time.perf_counter() - started, region=region, method=method, tile=tile)
        development.write_json(folder / 'runtime.json', timing)
        development.write_json(folder / 'status.json', state | {'state': 'complete', 'objects_n': len(final)})
        return state | {'state': 'complete'}
    except Exception as error:
        development.write_json(folder / 'status.json', state | {'state': 'failed', 'error': repr(error)})
        raise


def boundary_job(plan, output, config, folder, region, tile):
    from Code.refinement import guard_native_boundaries
    base = gpd.read_file(output / 'assembled' / region / 'guarded_overlap.gpkg')
    native = gpd.read_file(output / 'inputs' / region / 'common_native.gpkg')
    eligible = set(development.native_regularization_eligible(base, native))
    owned = {str(row.building_id) for row in base.itertuples() if (
        str(getattr(row, 'source_tile', '')) == tile and row.source == 'DL'
        or str(getattr(row, 'owner_tile_id', '')) == tile and row.source == 'OSM')}
    eligible &= owned
    diagnostics = []
    started = time.perf_counter()
    with development.supplement_context(config) as (dsm, gradient, project):
        proposed = guard_native_boundaries(base, dsm, gradient, project, eligible_ids=eligible,
            config=config['acm'], registration_config=config['alignment'], diagnostics=diagnostics)
    proposed = proposed.loc[proposed.building_id.astype(str).isin(eligible)].copy()
    write_native_gpkg(proposed, folder / 'proposals.gpkg')
    pd.DataFrame(diagnostics).to_csv(folder / 'diagnostics.csv', index=False)
    return proposed, {'native_cache_read_s': 0., 'native_cache_read_calls': 0,
        'boundary_proposal_s': time.perf_counter() - started, 'rigid_search_reused': True,
        'reused_final_geometry': str(output / 'assembled' / region / 'guarded_overlap.gpkg'),
        'neural_inference_s': None, 'neural_inference_executed': False,
        'timing_scope': 'Guarded native linefit proposal on completed main geometry; no new registration or inference'}


def assemble_region(plan, output, region, method):
    tiles = plan['regions'][region]
    verify_configuration_lock(plan, output, jobs=[(region, method, tile) for tile in tiles])
    target = output / 'assembled' / region / f'{method}.gpkg'
    if method != 'native_boundary_descriptive':
        development.assemble({'tiles': tiles}, output, region, method)
        invariants = _read(target.with_suffix('.invariants.json'))
        before = gpd.read_file(output / 'inputs' / region / 'append.gpkg')
        final = gpd.read_file(target)
    elif target.exists():
        invariants = _read(target.with_suffix('.invariants.json'))
        if invariants.get('status') != 'pass':
            raise ValueError('Incomplete native boundary assembly')
        before = gpd.read_file(output / 'assembled' / region / 'guarded_overlap.gpkg')
        final = gpd.read_file(target)
    else:
        from Code.refinement import finalize_native_boundary_proposals
        before = gpd.read_file(output / 'assembled' / region / 'guarded_overlap.gpkg')
        native = gpd.read_file(output / 'inputs' / region / 'common_native.gpkg')
        eligible = set(development.native_regularization_eligible(before, native))
        proposed = before.copy().set_index(before.building_id.astype(str))
        events = []
        for tile in tiles:
            job = completed_job_folder(output, region, method, tile)
            if job is None:
                raise ValueError('Incomplete native boundary tile')
            proposed = development.merge_supplement_rows(proposed, gpd.read_file(job / 'proposals.gpkg'), native_only=True)
            event_file = job / 'diagnostics.csv'
            if event_file.exists() and event_file.stat().st_size > 2:
                records = pd.read_csv(event_file).to_dict('records')
                for row in records:
                    row['run_tile'] = tile
                events.extend(records)
        ids = [str(event['building_id']) for event in events]
        if set(ids) != eligible or len(ids) != len(set(ids)):
            raise AssertionError('Native boundary source/owner context is missing or repeated')
        config = job_configuration(plan, output, region, method, tiles[0])
        final = finalize_native_boundary_proposals(before, proposed.reset_index(drop=True),
                                                    config=config['acm'], diagnostics=events)
        changed = {str(row.building_id) for row, old in zip(final.itertuples(), before.itertuples())
                   if row.geometry.wkb_hex != old.geometry.wkb_hex}
        if not changed <= eligible:
            raise AssertionError('Native boundary route changed a nonnative matched geometry')
        target.parent.mkdir(parents=True, exist_ok=True)
        write_native_gpkg(final, target)
        pd.DataFrame(events).to_csv(target.with_suffix('.events.csv'), index=False)
        invariants = {'status': 'pass', 'native_boundary_regularization': True,
            'only_native_matched_geometries_changed': True, 'native_geometry_preserved': False,
            'before_main_path': str(output / 'assembled' / region / 'guarded_overlap.gpkg'),
            'eligible_ids': sorted(eligible), 'changed_ids': sorted(changed), 'all_stage_identity_checks_n': len(tiles),
            'regional_collision_guard_enabled': True}
    left, right = (frame.set_index(frame.building_id.astype(str)) for frame in (before, final))
    if set(left.index) != set(right.index) or right.index.duplicated().any():
        raise AssertionError('Formal assembly lost or duplicated an identity')
    for column in ('source', 'owner_tile_id'):
        if not left[column].equals(right.loc[left.index, column]):
            raise AssertionError(f'Formal assembly changed original {column}')
    if increased_overlap_pairs(before.geometry.to_numpy(), right.loc[left.index].geometry.to_numpy(), .25).shape[1]:
        raise AssertionError('Formal assembly introduced a new conflict')
    invariants.update(identity_preserved=True, original_owner_preserved=True, deleted_n=0,
        last_valid_fallback_enabled=True, configuration_fingerprints_verified=True,
        configuration_selection_used_truth=False, original_prior_n=int(final.source.eq('OSM').sum()),
        final_n=len(final), configuration_selected=method == 'guarded_overlap')
    development.write_json(target.with_suffix('.invariants.json'), invariants)
    runtime = [_read(completed_job_folder(output, region, method, tile) / 'runtime.json') for tile in tiles]
    runtime_path = output / 'runtime' / region / f'{method}.csv'
    runtime_path.parent.mkdir(parents=True, exist_ok=True)
    if not runtime_path.exists():
        pd.DataFrame(runtime).to_csv(runtime_path, index=False)
    development.write_json(output / 'regions' / region / f'{method}.complete.json',
        {'status': 'pass', 'region': region, 'method': method, 'tiles_n': len(tiles),
         'configuration_selection_performed': False, 'runtime_path': str(runtime_path)})


def run_batch(protocol_path, plan, output, jobs, workers):
    pending = []
    for job in jobs:
        if completed_job_folder(output, *job) is None:
            pending.append(job)
        else:
            execute_job(plan, output, *job)
    errors, complete = [], len(jobs) - len(pending)
    def launch(job):
        environment = os.environ | {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
            'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
        result = subprocess.run([sys.executable, '-B', '-m', 'Code.experiments.sam3_backbone.formal_v1',
            '--protocol', str(protocol_path), '--job', *job], cwd=ROOT, env=environment,
            capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr[-3500:])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(launch, job): job for job in pending}
        for future in as_completed(futures):
            try:
                future.result()
                complete += 1
            except Exception as error:
                errors.append({'job': futures[future], 'error': repr(error)})
            state = {'state': 'running', 'phase': 'formal', 'jobs_n': len(jobs),
                     'complete_n': complete, 'errors': errors, 'last_job': futures[future]}
            development.write_json(output / 'progress.json', state)
            print(json.dumps(state), flush=True)
    if errors:
        raise RuntimeError('Formal jobs failed explicitly; preserve failed attempts and resume after inspection')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'configs/sam3_backbone/formal_v1.json')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--assemble-only', action='store_true')
    parser.add_argument('--job', nargs=3, metavar=('REGION', 'METHOD', 'TILE'))
    args = parser.parse_args()
    plan, metadata, output = load_protocol(args.protocol)
    if not 1 <= args.workers <= 16:
        raise ValueError('Use 1 to 16 formal tile jobs')
    if args.job:
        execute_job(plan, output, *args.job)
        return
    prepare(plan, metadata, output)
    if args.prepare_only:
        return
    verify_configuration_lock(plan, output)
    for methods in (('guarded_overlap',), ('no_consensus', 'no_overlap_alternative',
                     'no_contour_deformation', 'no_dsm_score', 'single_prior_evidence_descriptive'),
                    ('native_boundary_descriptive',)):
        jobs = [(region, method, tile) for region in plan['regions'] for method in methods
                for tile in plan['regions'][region]]
        if not args.assemble_only:
            run_batch(args.protocol.resolve(), plan, output, jobs, args.workers)
        for region in plan['regions']:
            for method in methods:
                assemble_region(plan, output, region, method)
    development.write_json(output / 'execution_complete.json', {'status': 'pass', 'phase': 'formal',
        'jobs_n': 153 * len(METHODS), 'regions_n': 3, 'automatic_configuration_selection': False,
        'locked_configuration': 'guarded_overlap', 'neural_inference_executed': False})


if __name__ == '__main__':
    main()
