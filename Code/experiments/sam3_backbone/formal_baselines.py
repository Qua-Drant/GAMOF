"""Saved-extractor sources, same-prior append, and last-queued prior methods.

No truth or saved performance metrics are read. Historical external modules are
imported for their algorithms; their mains and output writers are never called.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from Code.geometry import validate_buildings, write_native_gpkg
from Code.experiments.sam3_backbone.development_v2 import overlap_selection

EXTRACTORS = ('rsbuilding', 'skysense_o', 'cbrnet', 'hdnet', 'hisup',
              'deeplabv3plus', 'unet', 'ffl', 'polyworld')
PRIOR_METHODS = ('he2023_reproduction', 'vargas2019_reproduction')
REGIONS = ('Brooklyn', 'DanDong', 'GuangZhou')
BOOL_COLUMNS = {'fixed_prior_identity_diagnostics', 'requires_invariants',
                'configuration_selected', 'is_proposed_method'}
CASE_COLUMNS = ('region', 'method', 'role', 'vector_path', 'vector_layer',
                'prediction_id_field', 'invariants_path', 'runtime_complete_path',
                'fixed_prior_identity_diagnostics', 'requires_invariants', 'owner_filter')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    """Write only task-owned scientific state, never legacy files or hashes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def relative(path):
    return str(Path(path).absolute().relative_to(ROOT)).replace('\\', '/')


def _scalar(value, column):
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return ''
    if column in BOOL_COLUMNS:
        if value in (True, 'True', 'true', '1', 1):
            return 'true'
        if value in (False, 'False', 'false', '0', 0, ''):
            return 'false'
        raise ValueError(f'Invalid boolean {column}: {value!r}')
    return str(value)


def canonical_registry(rows):
    frame = pd.DataFrame(rows).copy()
    if frame.empty or not {'region', 'method', 'role'} <= set(frame):
        raise ValueError('An explicit nonempty case registry is required')
    if frame[['region', 'method']].duplicated().any():
        raise ValueError('Duplicate case identity')
    return sorted([{column: _scalar(row.get(column), column) for column in sorted(frame.columns)}
                   for row in frame.to_dict('records')], key=lambda row: (row['region'], row['method']))


def merge_cases(path, rows):
    """Maintain the one registry; repeated scientific rows must be identical."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('Core case_registry.csv must exist before adding baselines')
    existing = pd.read_csv(path, dtype=object).fillna('')
    incoming = pd.DataFrame(rows).fillna('')
    if not set(CASE_COLUMNS) <= set(incoming):
        raise ValueError('Baseline case schema incomplete')
    for frame in (existing, incoming):
        if frame[['region', 'method']].duplicated().any():
            raise ValueError('Repeated case keys')
    original = existing.set_index(['region', 'method'])
    add = []
    for row in incoming.to_dict('records'):
        key = row['region'], row['method']
        if key in original.index:
            before = original.loc[key]
            for column, value in row.items():
                if column in {'region', 'method'}:
                    continue
                if _scalar(before.get(column), column) != _scalar(value, column):
                    raise ValueError(f'Existing case science differs: {key}/{column}')
        else:
            add.append(row)
    if add:
        pd.concat([existing, pd.DataFrame(add)], ignore_index=True).fillna('').to_csv(path, index=False)
    return len(add)


def select_saved_owner(frame, tiles):
    """Use archived owner only; never infer an owner from execution or geometry."""
    required = {'building_id', 'source', 'owner_tile_id', 'geometry'}
    if not required <= set(frame) or not frame.source.eq('DL').all():
        raise ValueError('A standalone saved extractor with archived owners is required')
    validate_buildings(frame)
    if frame.building_id.isna().any() or frame.building_id.astype(str).duplicated().any():
        raise ValueError('Saved candidate identities must be unique and nonempty')
    missing = frame.owner_tile_id.isna() | frame.owner_tile_id.fillna('').astype(str).str.strip().eq('')
    keep = ~missing & frame.owner_tile_id.astype(str).isin(set(map(str, tiles)))
    return frame.loc[keep].copy(), {
        'source_population_n': len(frame), 'selected_original_owner_n': int(keep.sum()),
        'missing_owner_excluded_n': int(missing.sum()),
        'outside_selected_owner_excluded_n': int((~missing & ~keep).sum()),
        'owner_reassigned': False}


def zero_overlap_append(prior, candidates):
    """Exactly the development append rule, preserving identities and raw WKB."""
    if (prior.crs != candidates.crs or not prior.source.eq('OSM').all()
            or not candidates.source.eq('DL').all()):
        raise ValueError('Same CRS and an original OSM prior are required')
    validate_buildings(prior)
    validate_buildings(candidates)
    if (prior.building_id.astype(str).duplicated().any()
            or candidates.building_id.astype(str).duplicated().any()
            or set(prior.building_id.astype(str)) & set(candidates.building_id.astype(str))):
        raise ValueError('Prior and candidate identities must be disjoint and unique')
    ids, _, decisions = overlap_selection(prior, candidates)
    native = candidates[candidates.building_id.astype(str).isin(ids)].copy()
    result = gpd.GeoDataFrame(pd.concat([prior.copy(), native], ignore_index=True),
                              geometry='geometry', crs=prior.crs)
    index = result.set_index('building_id')
    for frame in (prior, native):
        if any(index.at[row.building_id, 'geometry'].wkb != row.geometry.wkb for row in frame.itertuples()):
            raise AssertionError('Append changed an original geometry')
    return result, decisions


def case(region, method, vector, inputs, *, role='baseline', family,
         owner_filter='none', completion='', fixed=False, source_context=''):
    return dict(region=region, method=method, role=role, vector_path=relative(vector),
        vector_layer='', prediction_id_field='building_id', invariants_path='',
        runtime_complete_path=relative(completion) if completion else '',
        fixed_prior_identity_diagnostics=fixed, requires_invariants=False,
        owner_filter=owner_filter, method_family=family, inputs_root=relative(inputs),
        source_context=source_context, configuration_selected=False, is_proposed_method=False)


def saved_cases(plan, output):
    if tuple(plan['baseline_methods']) != EXTRACTORS:
        raise ValueError('Only the nine preregistered saved extractors are allowed')
    sources = pd.read_csv(ROOT / plan['baseline_source_table'], dtype=str)
    rows = []
    for region in REGIONS:
        for method in EXTRACTORS:
            selected = sources[sources.region.eq(region) & sources.method.eq('external_' + method)]
            if len(selected) != 1:
                raise ValueError(f'Unique saved prediction source required: {region}/{method}')
            item = selected.iloc[0]
            source = Path(item.vector_relative)
            if source.is_absolute() or '..' in source.parts:
                raise ValueError('Project-relative prediction source required')
            path = ROOT / source
            if not path.is_file():
                raise FileNotFoundError(path)
            rows.append(case(region, method, path, output / 'inputs' / region,
                family='extractor', owner_filter='selected_original_owner',
                source_context='saved independent extraction; original archived owner subset; historical candidate and processing context retained'))
    return rows


def _inputs(output, region):
    prior = gpd.read_file(output / 'inputs' / region / 'prior.gpkg')
    if not prior.source.eq('OSM').all():
        raise ValueError('Formal original prior source differs')
    return prior


def append_saved_rsbuilding(plan, output):
    sources = {row['region']: row for row in saved_cases(plan, output) if row['method'] == 'rsbuilding'}
    rows = []
    for region in REGIONS:
        directory = output / 'baselines' / region
        target, completion = directory / 'osm_plus_rsbuilding.gpkg', directory / 'osm_plus_rsbuilding.completion.json'
        if target.exists():
            record = read_json(completion)
            if record.get('status') != 'pass' or record.get('protocol_id') != plan['protocol_id']:
                raise ValueError('Existing same-prior append is incomplete or from another protocol')
        else:
            prior = _inputs(output, region)
            source = ROOT / sources[region]['vector_path']
            native, population = select_saved_owner(gpd.read_file(source), plan['regions'][region])
            if native.crs != prior.crs:
                raise ValueError('Saved RSBuilding CRS differs from the canonical prior')
            result, decisions = zero_overlap_append(prior, native)
            directory.mkdir(parents=True, exist_ok=True)
            write_native_gpkg(result, target)
            write_json(completion, dict(status='pass', phase='formal', method='osm_plus_rsbuilding',
                protocol_id=plan['protocol_id'], region=region, prior_path=relative(output / 'inputs' / region / 'prior.gpkg'),
                saved_extractor=relative(source), candidate_population=population,
                original_prior_n=len(prior), append_n=int(decisions.action.eq('append').sum()),
                excluded_positive_overlap_n=int(decisions.action.ne('append').sum()),
                original_identities_preserved=True, prior_and_candidate_wkb_unchanged=True,
                append_rule='original-global-P0 positive intersection area exactly zero, boundary touching accepted',
                neural_inference=False, truth_read=False))
        rows.append(case(region, 'osm_plus_rsbuilding', target, output / 'inputs' / region,
            family='fusion', completion=completion, fixed=True,
            source_context='same formal P0 plus original-owner saved RSBuilding predictions, freshly appended using the development zero-positive-area-overlap rule'))
    return rows


def require_late_barriers(output, *, protocol_id=None):
    """Only completion state and full registry snapshots control the queue."""
    execution = read_json(output / 'execution_complete.json')
    if (execution.get('status') != 'pass' or execution.get('jobs_n') != 1071
            or execution.get('locked_configuration') != 'guarded_overlap'
            or execution.get('automatic_configuration_selection') is not False):
        raise ValueError('All fixed formal geometry jobs must complete before prior methods')
    marker = read_json(output / 'evaluation/nonprior_complete.json')
    registry = pd.read_csv(output / 'case_registry.csv', dtype=object).fillna('')
    current = registry[registry.role.ne('prior_guided_late')]
    expected = {(region, method) for region in REGIONS for method in (*EXTRACTORS, 'osm_plus_rsbuilding')}
    if not expected <= set(zip(current.region, current.method)):
        raise ValueError('Saved extractor and same-prior append cases are not all registered')
    if (marker.get('status') != 'pass' or marker.get('expected_cases_n') != len(current)
            or marker.get('completed_cases_n') != len(current)
            or (protocol_id is not None and marker.get('protocol_id') != protocol_id)
            or marker.get('truths') != ['T_auto', 'T_existing', 'T_part']
            or marker.get('views') != ['single_instance', 'geometry_grouped_v1']
            or canonical_registry(marker.get('case_registry_rows', [])) != canonical_registry(current)):
        raise ValueError('All current non-prior cases and grouped evaluations must finish first')


def _legacy_module(plan, method):
    directory = Path(plan['prior_guided_source_root'])
    path = directory / ('he2023_reproduction.py' if method == PRIOR_METHODS[0] else 'vargas_registration.py')
    if not path.is_file():
        raise FileNotFoundError(path)
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('gamof_saved_' + method, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.CONFIG != plan['prior_guided_parameters'][method]:
        raise ValueError('Saved prior-method numeric/configuration contract differs')
    # Only data lookup changes. The old main, writer, and output roots are unused.
    module.ROOT = ROOT
    return module, directory


def _saved_cache(plan, region, key, expected):
    cache = Path(plan['prior_guided_caches'][region][key])
    if cache != expected or not cache.is_file():
        raise ValueError(f'Preregistered unchanged prior-method cache required: {region}/{key}')
    return cache


def _prior_case(output, region, method):
    directory = output / 'baselines' / region
    return case(region, method, directory / (method + '.gpkg'), output / 'inputs' / region,
        role='prior_guided_late', family='prior_guided', fixed=True,
        completion=directory / (method + '.completion.json'),
        source_context='independent published-method reproduction with unchanged saved method settings and sensor/network caches; recomputed from the identical formal P0')


def run_he(plan, metadata, output, region):
    from shapely.affinity import rotate, translate
    method = PRIOR_METHODS[0]
    row = _prior_case(output, region, method)
    target, completion = ROOT / row['vector_path'], ROOT / row['runtime_complete_path']
    if target.exists():
        if read_json(completion).get('status') != 'pass':
            raise ValueError('Existing He output is incomplete')
        return row
    module, source = _legacy_module(plan, method)
    mosaic = _saved_cache(plan, region, 'he_dsm', source / 'he2023_formal_inputs' / region / 'dsm_mosaic.tif')
    cache = mosaic.parent
    prior = _inputs(output, region).sort_values('building_id', kind='stable').reset_index(drop=True)
    rows = metadata[metadata.tile_id.isin(plan['regions'][region])].to_dict('records')
    surface = module.Surface(rows, cache)
    groups = module.groups(prior.geometry.tolist())
    state_path = target.with_suffix('.groups.json')
    state = read_json(state_path) if state_path.exists() else dict(protocol_id=plan['protocol_id'],
        method=method, region=region, prior_ids=prior.building_id.astype(str).tolist(), groups=[])
    if state['protocol_id'] != plan['protocol_id'] or state['prior_ids'] != prior.building_id.astype(str).tolist():
        raise ValueError('He scientific checkpoint belongs to another prior')
    cached = {record['group_key']: record for record in state['groups']}
    result, records, started = prior.copy(), [], time.monotonic()
    for indices in groups:
        ids = prior.iloc[indices].building_id.astype(str).tolist()
        # The original method uses this stable identity key to define its RNG.
        # It is not a data/file integrity check.
        key = hashlib.sha256('|'.join(ids).encode()).hexdigest()
        seed = (module.CONFIG['seed'] + int(key[:8], 16)) % 2 ** 32
        if key in cached:
            record = cached[key]
            if record['building_ids'] != ids or record['seed'] != seed:
                raise ValueError('He group checkpoint context differs')
            value = (np.asarray(record['transform']), np.asarray(record['origin'])) if record['status'] == 'registered' else None
        else:
            value, record = surface.register(prior.iloc[indices].geometry.tolist(), seed)
            record = dict(record, group_key=key, building_ids=ids, seed=int(seed))
            if value is not None:
                record.update(transform=value[0].tolist(), origin=value[1].tolist())
        if value is not None:
            transform, origin = value
            for index in indices:
                result.at[index, 'geometry'] = translate(rotate(prior.at[index, 'geometry'],
                    transform[2], origin=tuple(origin), use_radians=False), xoff=transform[0], yoff=transform[1])
        records.append(record)
        write_json(state_path, dict(state, groups=records))
        print(json.dumps(dict(method=method, region=region, completed_groups=len(records), groups_n=len(groups))), flush=True)
    validate_buildings(result)
    if result.building_id.tolist() != prior.building_id.tolist():
        raise AssertionError('He changed original identities')
    write_native_gpkg(result, target)
    write_json(completion, dict(status='pass', phase='formal', protocol_id=plan['protocol_id'], method=method,
        region=region, input_prior_n=len(prior), output_n=len(result), original_identities_preserved=True,
        groups_n=len(groups), sensor_cache=str(cache / 'dsm_mosaic.tif'), source_module=str(source / 'he2023_reproduction.py'),
        configuration=module.CONFIG, runtime_s=time.monotonic() - started, truth_read=False,
        prior_dependent_geometry_recomputed=True, neural_inference=False))
    return row


def run_vargas(plan, output, region):
    import rasterio
    from shapely import STRtree
    from shapely.affinity import translate
    from skimage.filters import threshold_minimum
    method = PRIOR_METHODS[1]
    row = _prior_case(output, region, method)
    target, completion = ROOT / row['vector_path'], ROOT / row['runtime_complete_path']
    if target.exists():
        if read_json(completion).get('status') != 'pass':
            raise ValueError('Existing Vargas output is incomplete')
        return row
    module, source = _legacy_module(plan, method)
    mosaic = source / 'vargas_ground_inputs' / region / 'probability_mosaic.tif'
    candidate_path = source / 'vargas_native_regional' / region / method / 'buildings.gpkg'
    _saved_cache(plan, region, 'vargas_probability', mosaic)
    _saved_cache(plan, region, 'vargas_shape_candidates', candidate_path)
    prior = _inputs(output, region).sort_values('building_id', kind='stable').reset_index(drop=True)
    with rasterio.open(mosaic) as dataset:
        probability, affine = dataset.read(1), dataset.transform
        if dataset.crs != prior.crs:
            raise ValueError('Vargas cached mosaic and same-prior CRS differ')
    started, mapping = time.monotonic(), module.center_groups(prior.geometry.tolist())
    unary, supported, centers = [], [], []
    for indices in mapping:
        scores, valid = module.unary_surface(prior.iloc[indices].geometry.tolist(), probability, affine)
        unary.append(scores); supported.append(valid)
        centers.append(np.asarray([geom.centroid.coords[0] for geom in prior.iloc[indices].geometry]).mean(0))
    shifts = module.icm(np.asarray(unary), np.asarray(centers), np.asarray(supported))
    decisions = []
    for indices, shift, valid in zip(mapping, shifts, supported):
        for index in indices:
            prior.at[index, 'geometry'] = translate(prior.at[index, 'geometry'], xoff=shift[0], yoff=shift[1])
            decisions.append(dict(building_id=prior.at[index, 'building_id'], dx_m=float(shift[0]), dy_m=float(shift[1]), supported=bool(valid)))
    values = [module.mean_probability(geom, probability, affine) for geom in prior.geometry]
    available = np.asarray([value for value in values if value is not None])
    threshold, unavailable_reason = None, None
    if len(available):
        try:
            threshold = float(threshold_minimum(available, nbins=module.CONFIG['removal']['histogram_bins']))
            if not np.isfinite(threshold):
                raise ValueError('Nonfinite original-method histogram threshold')
        except (RuntimeError, ValueError) as error:
            threshold, unavailable_reason = None, str(error)
    retained = np.asarray([threshold is None or value is None or value >= threshold for value in values])
    removed = prior.loc[~retained, 'building_id'].astype(str).tolist()
    prior = prior.loc[retained].copy()
    native, population = select_saved_owner(gpd.read_file(candidate_path), plan['regions'][region])
    if native.crs != prior.crs:
        raise ValueError('Vargas native candidate and prior CRS differ')
    existing, added = STRtree(prior.geometry.tolist()), []
    for candidate in sorted(native.to_dict('records'), key=lambda value: (-value['score'], value['tile_id'], value['ordinal'])):
        geometry = candidate['geometry']
        if any(geometry.intersection(prior.geometry.iloc[int(i)]).area > 0
               for i in existing.query(geometry, predicate='intersects')):
            continue
        if any(geometry.intersection(previous['geometry']).area > 0 for previous in added):
            continue
        added.append(candidate)
    additions = gpd.GeoDataFrame(added, columns=native.columns, geometry='geometry', crs=prior.crs)
    result = gpd.GeoDataFrame(pd.concat([prior, additions], ignore_index=True), geometry='geometry', crs=prior.crs)
    validate_buildings(result)
    if result.building_id.astype(str).duplicated().any():
        raise AssertionError('Vargas output identities are repeated')
    target.parent.mkdir(parents=True, exist_ok=True)
    write_native_gpkg(result, target)
    decision_frame = pd.DataFrame(decisions)
    original_ids = _inputs(output, region).sort_values('building_id', kind='stable').building_id.astype(str)
    probability_by_id = dict(zip(original_ids, values))
    retained_by_id = dict(zip(original_ids, retained))
    decision_frame['aligned_mean_probability'] = decision_frame.building_id.map(probability_by_id)
    decision_frame['retained'] = decision_frame.building_id.map(retained_by_id)
    decision_frame.to_csv(target.with_suffix('.decisions.csv'), index=False)
    write_json(completion, dict(status='pass', phase='formal', protocol_id=plan['protocol_id'], method=method,
        region=region, input_prior_n=len(values), retained_prior_n=len(prior), deleted_prior_n=len(removed),
        removed_osm_ids=removed, added_n=len(additions), output_n=len(result), candidate_population=population,
        removal_threshold=threshold, removal_threshold_unavailable_reason=unavailable_reason,
        probability_cache=str(mosaic), native_candidate_cache=str(candidate_path), source_module=str(source / 'vargas_registration.py'),
        configuration=module.CONFIG, runtime_s=time.monotonic() - started,
        unchanged_unsupported_groups_n=int((~np.asarray(supported, dtype=bool)).sum()),
        prior_dependent_geometry_and_admission_recomputed=True, truth_read=False, neural_inference=False))
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--stage', choices=['registry', 'append', 'nonprior', 'prior-guided'], required=True)
    args = parser.parse_args(argv)
    from Code.experiments.sam3_backbone.formal_v1 import load_protocol
    plan, metadata, output = load_protocol(args.protocol)
    registry = output / 'case_registry.csv'
    if args.stage in {'registry', 'nonprior'}:
        merge_cases(registry, saved_cases(plan, output))
    if args.stage in {'append', 'nonprior'}:
        merge_cases(registry, append_saved_rsbuilding(plan, output))
    if args.stage == 'prior-guided':
        require_late_barriers(output, protocol_id=plan['protocol_id'])
        for method in PRIOR_METHODS:
            for region in REGIONS:
                row = run_he(plan, metadata, output, region) if method == PRIOR_METHODS[0] else run_vargas(plan, output, region)
                merge_cases(registry, [row])


if __name__ == '__main__':
    main()
