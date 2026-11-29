"""Shared mapping summary checks; synthetic interfaces, no truth metrics."""
import copy
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace, ModuleType
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import MultiPolygon, Polygon, box

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_mapping import load_policy, summarize
from Code.experiments.sam3_backbone import formal_baselines as baselines


class MappingSummaryTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / 'scratch/sam3_contract_fixtures/mapping_summary_tests'
        base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=base)
        self.root = Path(self.temp.name)
        self.reject = self.root / 'reject'; self.reject.mkdir()
        self.coherent = self.root / 'coherent'; self.coherent.mkdir()
        self.geometries = {
            'A': Polygon([(0, 0), (10, 0), (10, 10), (0, 10)],
                         [[(2, 2), (2, 4), (4, 4), (4, 2)]]),
            'B': box(0, 0, 10, 10),
            'C': MultiPolygon([box(20, 0, 22, 2), box(24, 0, 26, 2)]),
            'D': box(0, 0, 11, 10),
        }

    def tearDown(self):
        assert self.root.resolve().is_relative_to((ROOT / 'scratch/sam3_contract_fixtures/mapping_summary_tests').resolve())
        self.temp.cleanup()

    def fixture(self, root, policy, tile='bk_005'):
        folder = root / tile; common = folder / 'common'; common.mkdir(parents=True)
        coherent = policy == 'coherent_roof_fallback_v1'
        mapped = ['A', 'B', 'C', 'D'] if coherent else ['A', 'B', 'C']
        kept = ['C', 'D'] if coherent else ['A', 'C']
        frame = gpd.GeoDataFrame({'building_id': kept,
                                 'native_ground_geometry_wkb': [self.geometries[uid].wkb_hex for uid in kept]},
                                geometry=[self.geometries[uid] for uid in kept], crs='EPSG:32650')
        frame.to_file(common / 'sam3_standalone.gpkg', driver='GPKG', engine='pyogrio',
                      geometry_type='Unknown', promote_to_multi=False, index=False)
        provenance = {
            'tile_id': tile, 'state': 'success', 'common_state': 'success' if coherent else 'partial_mapping_rejections',
            'raw_native_mask_count': 4, 'native_instance_count': 4, 'producer_rejected_count': 0,
            'supported_instance_count': 4, 'common_candidate_count': len(frame),
            'cache_path': 'shared/cache.json', 'model': {'name': 'SAM3', 'source_commit': 'fixture'},
            'mapping': {'policy': policy, 'input_candidate_count': 4, 'mapped_candidate_count': len(mapped),
                        'dem_unusable_count': 1, 'rejected_candidate_count': 0 if coherent else 1,
                        'coherent_roof_fallback_accepted_count': int(coherent)},
            'window_dedup': {'retained_count_before_region_lock': len(kept), 'edge_touching_input_count': 1,
                             'possible_truncated_survivor_count': 1},
        }
        audit = [{'stage': 'native_support', 'reason': 'accepted', 'candidate_uid': uid}
                 for uid in ['A', 'B', 'C', 'D']]
        audit += [{'stage': 'native_rpc', 'reason': 'dem_mapping_unusable', 'candidate_uid': 'D',
                   'fallback_vertices': 2}]
        audit += [{'stage': 'native_rpc', 'reason': 'mapped', 'candidate_uid': uid,
                   'mapped_original_geometry_wkb': self.geometries[uid].wkb_hex, 'fallback_vertices': 2 if uid == 'D' else 0}
                  for uid in mapped]
        if not coherent:
            audit += [{'stage': 'native_rpc', 'reason': 'rejected_mapping_support', 'candidate_uid': 'D',
                       'failure_reason': 'invalid DEM topology', 'coherent_fallback': None}]
        audit += [{'stage': 'native_window_dedup', 'reason': 'retained' if uid in kept else 'suppressed',
                   'candidate_uid': uid} for uid in mapped]
        (folder / 'status.json').write_text(json.dumps({'state': 'interface_complete'}))
        (common / 'native_candidate_provenance.json').write_text(json.dumps(provenance))
        (common / 'native_candidate_audit.jsonl').write_text('\n'.join(json.dumps(row) for row in audit))
        return common, provenance, audit

    def pair(self):
        left = self.fixture(self.reject, 'reject_invalid')
        right = self.fixture(self.coherent, 'coherent_roof_fallback_v1')
        return left, right

    def test_recovered_population_and_valid_original_wkb_are_distinct(self):
        self.pair()
        report = summarize(self.reject, self.coherent, self.root / 'summary')
        comparison = report['comparisons'][0]
        self.assertEqual(comparison['common_uid_intersection'], 1)
        self.assertEqual(comparison['common_exact_geometry_equal'], 1)
        self.assertEqual(comparison['reject_only_common_uids'], ['A'])
        self.assertEqual(comparison['coherent_only_common_uids'], ['D'])
        self.assertEqual(comparison['pre_dedup_mapped_uid_intersection'], 3)
        self.assertEqual(comparison['pre_dedup_exact_geometry_equal'], 3)
        self.assertEqual(comparison['restored_raw_uids'], ['D'])
        self.assertEqual(report['totals']['reject_invalid']['mapping_rejections'], 1)
        self.assertEqual(report['totals']['coherent_roof_fallback_v1']['window_dedup_suppressed'], 2)
        # An unusable DEM audit and recovered mapped audit refer to one attempt.
        self.assertEqual(report['totals']['coherent_roof_fallback_v1']['dem_vertex_height_fallback_vertices'], 2)
        self.assertEqual(report['totals']['coherent_roof_fallback_v1']['dem_vertex_height_fallback_instances'], 1)
        self.assertIn('no truth', report['scope'])

    def test_partial_mapping_state_and_incomplete_tiles_remain_explicit(self):
        self.pair()
        folder = self.reject / 'bk_006'; folder.mkdir()
        (folder / 'status.json').write_text(json.dumps({'state': 'failed', 'error': 'DSM failure'}))
        report = summarize(self.reject, self.coherent, self.root / 'summary')
        self.assertEqual(report['incomplete_reject_tiles'], ['bk_006'])
        self.assertEqual(report['totals']['reject_invalid']['common_state_counts'], {'partial_mapping_rejections': 1})
        self.assertEqual(report['totals']['reject_invalid']['completed_tiles'], 1)

    def test_completed_status_does_not_hide_missing_artifact(self):
        common, _, _ = self.fixture(self.reject, 'reject_invalid')
        (common / 'native_candidate_audit.jsonl').unlink()
        with self.assertRaisesRegex(ValueError, 'lacks required artifacts'):
            load_policy(self.reject, 'reject_invalid')

    def test_zero_survivor_mapping_failures_are_distinct_from_legitimate_empty(self):
        for tile, state in [('bk_005', 'no_mappable_candidates_after_failures'),
                            ('bk_006', 'empty_native_prediction')]:
            common, provenance, _ = self.fixture(self.reject, 'reject_invalid', tile)
            empty = gpd.GeoDataFrame({'building_id': [], 'native_ground_geometry_wkb': []},
                                     geometry=[], crs='EPSG:32650')
            empty.to_file(common / 'sam3_standalone.gpkg', driver='GPKG', engine='pyogrio',
                          geometry_type='Unknown', promote_to_multi=False, index=False)
            failed = state == 'no_mappable_candidates_after_failures'
            n = 4 if failed else 0
            provenance.update(state='success' if failed else 'empty', common_state=state,
                              common_candidate_count=0,
                              raw_native_mask_count=n, native_instance_count=n, supported_instance_count=n)
            provenance['mapping'].update(input_candidate_count=n, mapped_candidate_count=0,
                                         rejected_candidate_count=n, dem_unusable_count=n)
            provenance['window_dedup'].update(retained_count_before_region_lock=0,
                                             edge_touching_input_count=0, possible_truncated_survivor_count=0)
            audit = [{'stage': 'native_support', 'reason': 'accepted', 'candidate_uid': uid}
                     for uid in ['A', 'B', 'C', 'D']] if failed else []
            if failed:
                for uid in ['A', 'B', 'C', 'D']:
                    audit += [{'stage': 'native_rpc', 'reason': reason, 'candidate_uid': uid}
                              for reason in ['dem_mapping_unusable', 'rejected_mapping_support']]
            (common / 'native_candidate_provenance.json').write_text(json.dumps(provenance))
            (common / 'native_candidate_audit.jsonl').write_text('\n'.join(json.dumps(row) for row in audit))
        data = load_policy(self.reject, 'reject_invalid')
        self.assertEqual([row['common_candidate_count'] for row in data['rows']], [0, 0])
        self.assertEqual([row['common_state'] for row in data['rows']],
                         ['no_mappable_candidates_after_failures', 'empty_native_prediction'])
        self.assertEqual([row['producer_state'] for row in data['rows']], ['success', 'empty'])
        self.assertEqual([row['mapping_rejections'] for row in data['rows']], [4, 0])

    def test_mixed_geometry_autopromotion_is_detected_and_only_diagnosed_explicitly(self):
        common, _, _ = self.fixture(self.reject, 'reject_invalid')
        frame = gpd.read_file(common / 'sam3_standalone.gpkg')
        self.assertEqual(frame.geometry.geom_type.tolist(), ['Polygon', 'MultiPolygon'])
        frame.to_file(common / 'sam3_standalone.gpkg', driver='GPKG', engine='pyogrio', index=False)
        with self.assertRaisesRegex(ValueError, 'geometry WKB'):
            load_policy(self.reject, 'reject_invalid')
        data = load_policy(self.reject, 'reject_invalid', allow_serialization_diagnostics=True)
        self.assertFalse(data['rows'][0]['export_geometry_wkb_pass'])
        self.assertEqual(data['rows'][0]['export_original_attribute_wkb_mismatch_count'], 1)

    def test_shared_uid_changed_geometry_is_reported_with_exact_comparison(self):
        (_, _, _), (common, provenance, audit) = self.pair()
        frame = gpd.read_file(common / 'sam3_standalone.gpkg')
        frame.at[0, 'geometry'] = MultiPolygon([box(20, 0, 22.5, 2), box(24, 0, 26, 2)])
        frame.at[0, 'native_ground_geometry_wkb'] = frame.geometry.iloc[0].wkb_hex
        (common / 'native_candidate_provenance.json').write_text(json.dumps(provenance))
        frame.to_file(common / 'sam3_standalone.gpkg', driver='GPKG', engine='pyogrio',
                      geometry_type='Unknown', promote_to_multi=False, index=False)
        report = summarize(self.reject, self.coherent, self.root / 'summary')
        self.assertEqual(report['comparisons'][0]['common_geometry_changed_uids'], ['C'])
        self.assertEqual(report['comparisons'][0]['pre_dedup_geometry_changed_uids'], [])

    def test_policy_source_identity_mismatch_and_duplicate_audit_are_rejected(self):
        (_, _, _), (common, provenance, _) = self.pair()
        provenance['cache_path'] = 'different/cache.json'
        (common / 'native_candidate_provenance.json').write_text(json.dumps(provenance))
        with self.assertRaisesRegex(ValueError, 'same neural cache/source'):
            summarize(self.reject, self.coherent, self.root / 'summary')
        audit_path = self.reject / 'bk_005/common/native_candidate_audit.jsonl'
        audit = [json.loads(line) for line in audit_path.read_text().splitlines()]
        audit.append(copy.deepcopy(next(row for row in audit if row['stage'] == 'native_rpc' and row['reason'] == 'mapped')))
        audit_path.write_text('\n'.join(json.dumps(row) for row in audit))
        with self.assertRaisesRegex(ValueError, 'denominators disagree'):
            load_policy(self.reject, 'reject_invalid')


class FormalSavedBaselineTests(unittest.TestCase):
    """Same-prior mechanisms and completion-only queue; synthetic data only."""
    def setUp(self):
        base = ROOT / 'scratch/sam3_contract_fixtures/formal_saved_baselines'
        base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=base)
        self.root = Path(self.temp.name)
        self.prior = gpd.GeoDataFrame({'building_id': ['a', 'b', 'c'], 'source': ['OSM'] * 3,
            'owner_tile_id': ['t'] * 3}, geometry=[box(0, 0, 1, 1), box(10, 0, 11, 1),
            box(20, 0, 21, 1)], crs='EPSG:32618')

    def tearDown(self):
        assert self.root.resolve().is_relative_to((ROOT / 'scratch/sam3_contract_fixtures/formal_saved_baselines').resolve())
        self.temp.cleanup()

    def native(self, names, geometries, owners=None):
        return gpd.GeoDataFrame({'building_id': names, 'source': ['DL'] * len(names),
            'owner_tile_id': owners or ['t'] * len(names)}, geometry=geometries, crs=self.prior.crs)

    def test_zero_positive_overlap_touch_is_accepted_without_geometry_change(self):
        native = self.native(['touch', 'tiny_overlap', 'far'],
            [box(1, 0, 2, 1), box(.999999, 0, 2, 1), MultiPolygon([box(30, 0, 31, 1), box(32, 0, 33, 1)])])
        result, decisions = baselines.zero_overlap_append(self.prior, native)
        self.assertEqual(result.building_id.tolist(), ['a', 'b', 'c', 'touch', 'far'])
        self.assertEqual(decisions.set_index('candidate_uid').at['tiny_overlap', 'action'], 'single_prior_alternative')
        originals = pd.concat([self.prior, native]).set_index('building_id')
        self.assertTrue(all(row.geometry.wkb == originals.at[row.building_id, 'geometry'].wkb for row in result.itertuples()))

    def test_append_population_comes_from_current_prior_not_old_fused_population(self):
        native = self.native(['formerly_blocked'], [box(30, 0, 31, 1)])
        old = gpd.GeoDataFrame(pd.concat([self.prior, self.prior.iloc[:1].assign(building_id='outside',
            geometry=[box(30, 0, 31, 1)])], ignore_index=True), crs=self.prior.crs)
        self.assertNotIn('formerly_blocked', set(baselines.zero_overlap_append(old, native)[0].building_id))
        self.assertIn('formerly_blocked', set(baselines.zero_overlap_append(self.prior, native)[0].building_id))

    def test_saved_owner_never_uses_source_tile_or_geometry_to_fill_missing_owner(self):
        native = self.native(['selected', 'missing', 'outside'], [box(30, 0, 31, 1)] * 3, ['t', None, 'u'])
        native['source_tile'] = 't'
        kept, counts = baselines.select_saved_owner(native, ['t'])
        self.assertEqual(kept.building_id.tolist(), ['selected'])
        self.assertEqual(counts['missing_owner_excluded_n'], 1)
        self.assertEqual(counts['outside_selected_owner_excluded_n'], 1)
        self.assertFalse(counts['owner_reassigned'])

    def test_append_rejects_identity_collision(self):
        with self.assertRaisesRegex(ValueError, 'identities'):
            baselines.zero_overlap_append(self.prior, self.native(['a'], [box(30, 0, 31, 1)]))

    def case_row(self, region='Brooklyn', method='rsbuilding', role='baseline'):
        return dict(region=region, method=method, role=role, vector_path='fixture.gpkg', vector_layer='',
            prediction_id_field='building_id', invariants_path='', runtime_complete_path='',
            fixed_prior_identity_diagnostics=False, requires_invariants=False, owner_filter='selected_original_owner')

    def test_single_registry_union_is_idempotent_and_refuses_scientific_changes(self):
        path = self.root / 'case_registry.csv'
        initial = self.case_row(method='guarded_overlap', role='main')
        pd.DataFrame([initial]).to_csv(path, index=False)
        row = self.case_row()
        self.assertEqual(baselines.merge_cases(path, [row]), 1)
        self.assertEqual(baselines.merge_cases(path, [row]), 0)
        with self.assertRaisesRegex(ValueError, 'science differs'):
            baselines.merge_cases(path, [row | {'vector_path': 'changed.gpkg'}])
        self.assertEqual(len(pd.read_csv(path)), 2)

    def queue_fixture(self):
        rows = [self.case_row(region=region, method=method) for region in baselines.REGIONS
                for method in (*baselines.EXTRACTORS, 'osm_plus_rsbuilding')]
        pd.DataFrame(rows).to_csv(self.root / 'case_registry.csv', index=False)
        baselines.write_json(self.root / 'execution_complete.json', dict(status='pass', jobs_n=1071,
            locked_configuration='guarded_overlap', automatic_configuration_selection=False))
        marker = dict(status='pass', protocol_id='fixture', expected_cases_n=len(rows), completed_cases_n=len(rows),
            case_registry_rows=rows, truths=['T_auto', 'T_existing', 'T_part'],
            views=['single_instance', 'geometry_grouped_v1'])
        path = self.root / 'evaluation/nonprior_complete.json'
        baselines.write_json(path, marker)
        return marker, path

    def test_late_queue_uses_current_registry_snapshot_and_group_completion(self):
        marker, path = self.queue_fixture()
        baselines.require_late_barriers(self.root, protocol_id='fixture')
        baselines.write_json(path, marker | {'views': ['single_instance']})
        with self.assertRaisesRegex(ValueError, 'grouped evaluations'):
            baselines.require_late_barriers(self.root, protocol_id='fixture')
        baselines.write_json(path, marker)
        frame = pd.read_csv(self.root / 'case_registry.csv')
        frame.loc[0, 'vector_path'] = 'new_source.gpkg'
        frame.to_csv(self.root / 'case_registry.csv', index=False)
        with self.assertRaisesRegex(ValueError, 'grouped evaluations'):
            baselines.require_late_barriers(self.root, protocol_id='fixture')

    def test_late_queue_does_not_use_any_performance_score(self):
        marker, path = self.queue_fixture()
        baselines.write_json(path, marker | {'object_f1': -123, 'boundary_f1': None})
        baselines.require_late_barriers(self.root, protocol_id='fixture')

    def test_he_imported_algorithm_uses_current_prior_and_new_output_only(self):
        output, source, region = self.root / 'new', self.root / 'legacy', 'Brooklyn'
        inputs = output / 'inputs' / region
        inputs.mkdir(parents=True)
        self.prior.to_file(inputs / 'prior.gpkg', driver='GPKG', index=False)
        cache = source / 'he2023_formal_inputs' / region / 'dsm_mosaic.tif'
        cache.parent.mkdir(parents=True)
        cache.touch()
        class Surface:
            def __init__(self, rows, directory):
                assert directory == cache.parent
            def register(self, geometries, seed):
                if geometries[0].centroid.x < 5:
                    return (np.array([1., 0., 0.]), np.array([0., 0.])), {'status': 'registered'}
                return None, {'status': 'unchanged_no_ground_support'}
        module = SimpleNamespace(CONFIG={'seed': 123}, Surface=Surface, groups=lambda geometries: [[0], [1], [2]])
        plan = dict(protocol_id='fixture', regions={region: ['t']},
            prior_guided_caches={region: {'he_dsm': str(cache)}})
        with patch.object(baselines, '_legacy_module', return_value=(module, source)):
            row = baselines.run_he(plan, pd.DataFrame([dict(tile_id='t')]), output, region)
        result = gpd.read_file(ROOT / row['vector_path']).set_index('building_id')
        self.assertEqual(set(result.index), {'a', 'b', 'c'})
        self.assertEqual(result.at['a', 'geometry'].bounds, (1., 0., 2., 1.))
        self.assertEqual(result.at['b', 'geometry'].wkb, self.prior.iloc[1].geometry.wkb)
        self.assertEqual([path.relative_to(source).as_posix() for path in source.rglob('*') if path.is_file()],
            ['he2023_formal_inputs/Brooklyn/dsm_mosaic.tif'])

    def test_vargas_same_prior_recomputes_removal_and_preserves_uid_diagnostics(self):
        import rasterio
        from rasterio.transform import from_origin
        output, source, region = self.root / 'new', self.root / 'legacy', 'Brooklyn'
        inputs = output / 'inputs' / region
        inputs.mkdir(parents=True)
        self.prior.to_file(inputs / 'prior.gpkg', driver='GPKG', index=False)
        mosaic = source / 'vargas_ground_inputs' / region / 'probability_mosaic.tif'
        mosaic.parent.mkdir(parents=True)
        with rasterio.open(mosaic, 'w', driver='GTiff', height=4, width=4, count=1,
                dtype='float32', crs=self.prior.crs, transform=from_origin(0, 100, 1, 1)) as dataset:
            dataset.write(np.ones((4, 4), dtype='float32'), 1)
        candidates = self.native(['d', 'outside'], [box(40, 0, 41, 1), box(50, 0, 51, 1)], ['t', 'u'])
        candidates['score'], candidates['tile_id'], candidates['ordinal'] = 1., 't', [0, 1]
        path = source / 'vargas_native_regional' / region / 'vargas2019_reproduction' / 'buildings.gpkg'
        path.parent.mkdir(parents=True)
        candidates.to_file(path, driver='GPKG', index=False)
        module = SimpleNamespace(CONFIG={'removal': {'histogram_bins': 256}},
            center_groups=lambda geometries: [[0, 2], [1]],
            unary_surface=lambda geometries, array, affine: (np.zeros(3721), True),
            icm=lambda unary, centers, support: np.array([[1., 0.], [0., 0.]]),
            mean_probability=lambda geometry, array, affine: .2 if geometry.centroid.x > 20 else .8)
        filters = ModuleType('skimage.filters')
        filters.threshold_minimum = lambda array, nbins: .5
        package = ModuleType('skimage'); package.filters = filters
        plan = dict(protocol_id='fixture', regions={region: ['t']}, prior_guided_caches={region: {
            'vargas_probability': str(mosaic), 'vargas_shape_candidates': str(path)}})
        with patch.object(baselines, '_legacy_module', return_value=(module, source)), patch.dict(
                sys.modules, {'skimage': package, 'skimage.filters': filters}):
            row = baselines.run_vargas(plan, output, region)
        result = gpd.read_file(ROOT / row['vector_path']).set_index('building_id')
        self.assertEqual(set(result.index), {'a', 'b', 'd'})
        completion = json.loads((ROOT / row['runtime_complete_path']).read_text())
        self.assertEqual(completion['removed_osm_ids'], ['c'])
        decisions = pd.read_csv((ROOT / row['vector_path']).with_suffix('.decisions.csv')).set_index('building_id')
        self.assertFalse(decisions.at['c', 'retained'])
        self.assertTrue(decisions.at['b', 'retained'])
        self.assertEqual(decisions.at['c', 'aligned_mean_probability'], .2)
        self.assertEqual(decisions.at['b', 'dx_m'], 0.)


if __name__ == '__main__':
    unittest.main()
