"""Exact mapping denominators and independently checked method differences."""
import sys
import unittest
import copy
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from summarize_development import aggregate_mapping, compare_routes, complete_primary_composite, mapping_record
from summarize_development import exact_prediction_comparison, timing_replay_configuration, timing_replay_job
from summarize_development import runtime_tables
from summarize_development import dropped_identity_records


def provenance(native=10, supported=8, mapped=6, rejected=2, unusable=3, fallback=1, retained=5):
    return {"native_instance_count": native, "supported_instance_count": supported,
            "raw_native_mask_count": native + 1, "common_candidate_count": retained,
            "common_state": "partial_mapping_rejections", "cache_path": "fixture/cache.json", "whitelist": {"applied": False},
            "mapping": {"policy": "coherent_roof_fallback_v1", "input_candidate_count": supported,
                        "mapped_candidate_count": mapped, "rejected_candidate_count": rejected,
                        "dem_unusable_count": unusable, "coherent_roof_fallback_accepted_count": fallback},
            "window_dedup": {"retained_count_before_region_lock": retained, "possible_truncated_survivor_count": 1}}


class DevelopmentSummaryTests(unittest.TestCase):
    def test_unmeasured_stage_boundary_is_not_ranked_as_a_two_metric_mean(self):
        records = pd.DataFrame([
            {"method": "final", "area_f1": .8, "object_f1": .4, "boundary_f1": .6},
            {"method": "stage", "area_f1": .9, "object_f1": .5, "boundary_f1": float("nan")},
            {"method": "failed_boundary", "area_f1": .9, "object_f1": .5, "boundary_f1": float("inf")},
        ], index=[4, 8, 12])
        result = complete_primary_composite(records)
        self.assertAlmostEqual(result.loc[4, "primary_composite"], .6)
        self.assertTrue(pd.isna(result.loc[8, "primary_composite"]))
        self.assertTrue(pd.isna(result.loc[12, "primary_composite"]))
        self.assertNotIn("primary_composite", records)

    def test_absent_boundary_column_keeps_composite_unavailable(self):
        result = complete_primary_composite(pd.DataFrame([{"area_f1": .9, "object_f1": .5}]))
        self.assertTrue(pd.isna(result.primary_composite.iloc[0]))

    def test_score_and_image_support_losses_keep_different_denominators(self):
        row = mapping_record(provenance(), tile_id="fixture", label="coherent",
                             support_counts={"accepted": 8, "rejected_score": 1, "rejected_invalid_image_support": 1})
        totals = aggregate_mapping(pd.DataFrame([row])).iloc[0]
        self.assertEqual(totals.score_rejected_n, 1)
        self.assertEqual(totals.image_support_rejected_n, 1)
        self.assertEqual(totals.pre_mapping_rejected_n, 2)
        self.assertEqual(totals.score_rejection_rate, .1)
        self.assertAlmostEqual(totals.image_support_rejection_rate_given_score_pass, 1 / 9)
        self.assertEqual(totals.mapping_rejection_rate, 2 / 8)
        self.assertEqual(totals.window_suppression_rate, 1 / 6)
        self.assertEqual(totals.coherent_fallback_acceptance_rate_given_unusable, 1 / 3)

    def test_count_conservation_fails_instead_of_guessing(self):
        item = provenance(mapped=5)
        with self.assertRaisesRegex(ValueError, "count conservation"):
            mapping_record(item, tile_id="fixture", label="coherent", support_counts={"accepted": 8, "rejected_score": 2})
        with self.assertRaisesRegex(ValueError, "event conservation"):
            mapping_record(provenance(), tile_id="fixture", label="coherent", support_counts={"accepted": 8})

    def test_all_mapping_rejected_is_not_legitimate_empty_model_prediction(self):
        item = provenance(native=2, supported=2, mapped=0, rejected=2, unusable=2, fallback=0, retained=0)
        item["common_state"] = "no_mappable_candidates_after_failures"
        item["window_dedup"]["possible_truncated_survivor_count"] = 0
        row = mapping_record(item, tile_id="fixture", label="reject", support_counts={"accepted": 2})
        total = aggregate_mapping(pd.DataFrame([row])).iloc[0]
        self.assertEqual(total.all_mapping_rejected_tiles_n, 1)
        self.assertEqual(total.legitimate_empty_native_tiles_n, 0)
        self.assertTrue(pd.isna(total.window_suppression_rate))

    def test_aggregate_rates_pool_exact_counts_instead_of_tile_means(self):
        first = mapping_record(provenance(), tile_id="a", label="coherent", support_counts={"accepted": 8, "rejected_score": 1, "rejected_invalid_image_support": 1})
        second = mapping_record(provenance(native=2, supported=2, mapped=2, rejected=0, unusable=0, fallback=0, retained=2),
                                tile_id="b", label="coherent", support_counts={"accepted": 2})
        total = aggregate_mapping(pd.DataFrame([first, second])).iloc[0]
        self.assertEqual(total.mapping_input_n, 10)
        self.assertEqual(total.mapping_rejection_rate, .2)
        self.assertEqual(total.tiles_n, 2)

    def test_comparison_uses_percentage_points_and_fixed_recovery_counts(self):
        rows = []
        for method, value, recovered in [("M0", .3, 0), ("sam3_native", .4, 7), ("osm_plus_sam3_native", .5, 8),
                                         ("gamof_sam3_full", .55, 9), ("osm_geometry_only_preserve_sam3", .6, 10)]:
            rows.append({"method": method, "area_f1": value, "object_f1": value, "boundary_f1": value,
                         "primary_composite": value, "n_matched": 20, "n_fp": 10, "n_fn": 10,
                         "n_missing_recovered": recovered})
        comparisons = compare_routes(pd.DataFrame(rows))
        row = comparisons.loc[comparisons.method.eq("osm_geometry_only_preserve_sam3") & comparisons.reference.eq("osm_plus_sam3_native")].iloc[0]
        self.assertAlmostEqual(row.area_f1_delta_pp, 10.)
        self.assertEqual(row.fixed_missing_recovered_delta, 2)


class DroppedIdentityTests(unittest.TestCase):
    def test_removed_identity_status_uses_preceding_matching_and_keeps_roi_distinct(self):
        import geopandas as gpd
        from shapely.geometry import box
        before = gpd.GeoDataFrame({'building_id': ['tp', 'fp', 'outside', 'kept'],
            'source': ['OSM', 'DL', 'OSM', 'DL'],
            'geometry': [box(0, 0, 1, 1), box(2, 0, 3, 1), box(10, 0, 11, 1), box(4, 0, 5, 1)]}, crs=32618)
        matching = pd.DataFrame([
            {'prediction_id': 'tp', 'gt_id': 'ref', 'object_status': 'TP', 'match_iou': .8},
            {'prediction_id': 'fp', 'gt_id': None, 'object_status': 'FP', 'match_iou': .2},
            {'prediction_id': None, 'gt_id': 'missing_ref', 'object_status': 'FN', 'match_iou': None}])
        result = pd.DataFrame(dropped_identity_records(before, before.iloc[[3]], matching, box(-1, -1, 8, 3))).set_index('building_id')
        self.assertEqual(set(result.index), {'tp', 'fp', 'outside'})
        self.assertEqual(result.loc['tp', 'before_object_status'], 'TP')
        self.assertEqual(result.loc['tp', 'before_gt_id'], 'ref')
        self.assertEqual(result.loc['fp', 'before_object_status'], 'FP')
        self.assertEqual(result.loc['outside', 'before_object_status'], 'outside_ROI')
        self.assertFalse(result.loc['outside', 'before_inside_roi'])

    def test_duplicate_preceding_prediction_records_are_rejected(self):
        import geopandas as gpd
        from shapely.geometry import box
        before = gpd.GeoDataFrame({'building_id': ['x'], 'source': ['DL'], 'geometry': [box(0, 0, 1, 1)]}, crs=32618)
        matching = pd.DataFrame([{'prediction_id': 'x', 'gt_id': 'g', 'object_status': 'TP', 'match_iou': .8}] * 2)
        with self.assertRaisesRegex(ValueError, 'One preceding matching'):
            dropped_identity_records(before, before.iloc[:0], matching, box(-1, -1, 2, 2))


class RegistrationGuardRunnerTests(unittest.TestCase):
    def test_identical_snapshots_are_deduplicated_but_conflicting_ones_fail(self):
        from Code.experiments.sam3_backbone.development_v2 import consensus_snapshot_geometries
        frame = pd.DataFrame({'building_id': ['native', 'native', 'osm'],
            'stage': ['consensus'] * 3, 'consensus_geometry_wkb': ['a', 'a', 'b']})
        self.assertEqual(consensus_snapshot_geometries(frame), {'native': 'a', 'osm': 'b'})
        frame.loc[1, 'consensus_geometry_wkb'] = 'different'
        with self.assertRaisesRegex(AssertionError, 'Conflicting consensus'):
            consensus_snapshot_geometries(frame)

    def test_recovery_has_no_path_past_an_incomplete_174_replay_barrier(self):
        from Code.experiments.sam3_backbone.development_v2 import require_registration_replay
        base = (HERE.parents[2] / 'scratch/sam3_contract_fixtures/summary_timing_tests').resolve()
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as temporary:
            root = Path(temporary)
            plan = {'tiles': [f't{i}' for i in range(29)],
                    'stress_scenarios': [{'name': f's{i}'} for i in range(6)]}
            with self.assertRaisesRegex(ValueError, 'All 174'):
                require_registration_replay(plan, root)
            (root / 'replay_complete.json').write_text(json.dumps({'status': 'pass', 'tile_scenario_checks_n': 173}))
            with self.assertRaisesRegex(ValueError, 'All 174'):
                require_registration_replay(plan, root)
            (root / 'replay_complete.json').write_text(json.dumps({'status': 'pass', 'tile_scenario_checks_n': 174}))
            with self.assertRaisesRegex(ValueError, 'Missing exact baseline'):
                require_registration_replay(plan, root)

    def test_recovery_verifies_safe_updates_native_geometry_and_immutable_collision_baseline(self):
        import geopandas as gpd
        from shapely.geometry import box
        from Code.experiments.sam3_backbone.development_v2 import check_recovery_invariants
        initial = gpd.GeoDataFrame({'building_id': ['eligible', 'safe', 'native'],
            'source': ['OSM', 'OSM', 'DL'], 'owner_tile_id': ['t'] * 3,
            'source_tile': [None, None, 't'],
            'geometry': [box(0, 0, 1, 1), box(4, 0, 5, 1), box(8, 0, 9, 1)]}, crs=32618)
        safe = initial.copy(); safe.loc[1, 'geometry'] = box(4.1, 0, 5.1, 1)
        recovered = safe.copy(); recovered.loc[0, 'geometry'] = box(.1, 0, 1.1, 1)
        events = [{'stage': 'registration_recovery', 'reason': 'accepted_object', 'building_id': 'eligible'}]
        result = check_recovery_invariants(initial, safe, recovered, {'eligible'}, events, .25)
        self.assertTrue(result['safe_updates_preserved'])
        self.assertEqual(result['changed_ids'], ['eligible'])
        broken = recovered.copy(); broken.loc[1, 'geometry'] = initial.geometry.iloc[1]
        with self.assertRaisesRegex(AssertionError, 'protected or rejected'):
            check_recovery_invariants(initial, safe, broken, {'eligible'}, events, .25)
        broken = recovered.copy(); broken.loc[2, 'geometry'] = box(8.1, 0, 9.1, 1)
        with self.assertRaisesRegex(AssertionError, 'protected or rejected'):
            check_recovery_invariants(initial, safe, broken, {'eligible'}, events, .25)
        broken = recovered.copy(); broken.loc[0, 'geometry'] = box(4, 0, 5, 1)
        with self.assertRaisesRegex(AssertionError, 'immutable initial'):
            check_recovery_invariants(initial, safe, broken, {'eligible'}, events, .25)

    def test_protocol_rejects_extra_mechanisms_formal_execution_or_disabled_consensus(self):
        from Code.experiments.sam3_backbone.development_v2 import load_registration_guard
        base = (HERE.parents[2] / 'scratch/sam3_contract_fixtures/summary_timing_tests').resolve()
        base.mkdir(parents=True, exist_ok=True)
        protocol = json.loads((HERE.parents[2] / 'configs/sam3_backbone/registration_guard_development_v1.json').read_text())
        changes = [('new_variant_limit', 4), ('allow_formal_execution', True),
                   ('candidate_configurations', [*protocol['candidate_configurations'], 'extra'])]
        with tempfile.TemporaryDirectory(dir=base) as temporary:
            path = Path(temporary) / 'protocol.json'
            for key, value in changes:
                changed = copy.deepcopy(protocol); changed[key] = value
                path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, 'preregistered three-mechanism'):
                    load_registration_guard(path)
            changed = copy.deepcopy(protocol); changed['common_design']['consensus_enabled'] = False
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'preregistered three-mechanism'):
                load_registration_guard(path)


class TimingReplayTests(unittest.TestCase):
    def setUp(self):
        import geopandas as gpd
        from shapely.geometry import box
        self.base = (HERE.parents[2] / 'scratch/sam3_contract_fixtures/summary_timing_tests').resolve()
        self.base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=self.base)
        self.root = Path(self.temporary.name)
        self.v2 = self.root / 'v2'
        self.original = self.v2 / 'tiles/full/guarded_overlap/bk_005'
        (self.original / 'pipeline').mkdir(parents=True)
        (self.v2 / 'evaluation').mkdir()
        (self.v2 / 'evaluation/selection.json').write_text(json.dumps(
            {'status': 'pass', 'selected_configuration': 'guarded_overlap'}), encoding='utf8')
        self.config = {'alignment': {'use_consensus': True, 'height_weight': 20.},
                       'experiment': {'save_intermediates': True, 'diagnostics_enabled': True,
                                      'registration_reuse': 'source/pipeline'},
                       'acm': {'regularization_enabled': False}}
        (self.original / 'configuration.json').write_text(json.dumps(self.config), encoding='utf8')
        self.plan = {'tiles': ['bk_005'], 'candidate_configurations': ['guarded', 'guarded_overlap']}
        self.frame = gpd.GeoDataFrame({'building_id': ['a'], 'source': ['OSM'],
                                       'geometry': [box(0, 0, 2, 2)]}, crs=32618)
        self.frame.to_file(self.original / 'pipeline/buildings.gpkg', index=False)

    def tearDown(self):
        self.temporary.cleanup()

    def configuration_patches(self):
        return (patch('Code.experiments.sam3_backbone.development_v2.completed_job_folder', return_value=self.original),
                patch('Code.experiments.sam3_backbone.development_v2.job_configuration', return_value=copy.deepcopy(self.config)))

    def test_only_registration_reuse_is_removed_and_diagnostics_are_retained(self):
        first, second = self.configuration_patches()
        with first, second:
            config, original = timing_replay_configuration(self.v2, self.plan, 'bk_005')
        self.assertNotIn('registration_reuse', config['experiment'])
        expected = copy.deepcopy(self.config)
        expected['experiment'].pop('registration_reuse')
        self.assertEqual(config, expected)
        self.assertEqual(original, self.original)

    def test_configuration_change_or_formal_tile_fails_before_execution(self):
        changed = copy.deepcopy(self.config)
        changed['alignment']['height_weight'] = 19.
        with patch('Code.experiments.sam3_backbone.development_v2.completed_job_folder', return_value=self.original), \
             patch('Code.experiments.sam3_backbone.development_v2.job_configuration', return_value=changed):
            with self.assertRaisesRegex(ValueError, 'differs beyond'):
                timing_replay_configuration(self.v2, self.plan, 'bk_005')
        with self.assertRaisesRegex(ValueError, 'outside the 29'):
            timing_replay_configuration(self.v2, self.plan, 'bk_001')

    def test_prediction_comparison_detects_geometry_source_and_identity_changes(self):
        from shapely.affinity import translate
        changed = self.frame.copy()
        changed.at[0, 'geometry'] = translate(changed.geometry.iloc[0], xoff=1e-7)
        self.assertEqual(exact_prediction_comparison(self.frame, changed)['changed_ids'], ['a'])
        changed = self.frame.assign(source='DL')
        self.assertEqual(exact_prediction_comparison(self.frame, changed)['status'], 'failed')
        changed = self.frame.assign(building_id='new')
        result = exact_prediction_comparison(self.frame, changed)
        self.assertEqual(result['missing_ids'], ['a'])
        self.assertEqual(result['added_ids'], ['new'])

    def test_job_stops_on_prediction_difference_without_modifying_source(self):
        from shapely.affinity import translate
        def execute(config, destination):
            destination.mkdir()
            changed = self.frame.copy()
            changed.at[0, 'geometry'] = translate(changed.geometry.iloc[0], xoff=1.)
            changed.to_file(destination / 'buildings.gpkg', index=False)
        first, second = self.configuration_patches()
        with first, second, patch('Code.experiments.sam3_backbone.development_v2.load_protocol', return_value=(self.plan, None)), \
             patch('Code.pipeline.run', side_effect=execute), patch('summarize_development.require_output_path', side_effect=lambda path, **kwargs: path):
            with self.assertRaisesRegex(RuntimeError, 'changed scientific predictions'):
                timing_replay_job(self.v2, self.root / 'output', 'bk_005')
        comparison = json.loads((self.root / 'output/timing_replay/bk_005/comparison.json').read_text())
        self.assertEqual(comparison['status'], 'failed')
        self.assertEqual(comparison['changed_ids'], ['a'])


class RuntimeSummaryTests(unittest.TestCase):
    def observation(self):
        common = {'scenario': 'full', 'method': 'guarded_overlap', 'tile': 'bk_005',
                  'started_utc': '2026-10-16T00:00:00+00:00', 'finished_utc': '2026-10-16T00:00:10+00:00',
                  'stage_sum_s': 3., 'stages': {'registered': 1., 'osm': 2.}}
        return {'rows': [common | {'category': 'original_execution', 'pipeline_runtime_s': 10., 'registered_s': 1.,
            'parent_registered_s': 6., 'registration_reused': True, 'composed_no_reuse_cost_s': 15.},
            common | {'category': 'no_reuse_timing_replay', 'pipeline_runtime_s': 13., 'registered_s': 6.,
            'parent_registered_s': None, 'registration_reused': False, 'composed_no_reuse_cost_s': 13.}],
            'timing_replay_execution': {'wall_seconds': 20.}}

    def test_measured_reuse_composed_and_batch_times_are_separate(self):
        frame, summary = runtime_tables(self.observation())
        self.assertEqual(list(frame.pipeline_runtime_s), [10., 13.])
        self.assertEqual(list(frame.composed_no_reuse_cost_s), [15., 13.])
        original = summary.loc[summary.category.eq('original_execution')].iloc[0]
        replay = summary.loc[summary.category.eq('no_reuse_timing_replay')].iloc[0]
        self.assertTrue(pd.isna(original.batch_wall_s))
        self.assertEqual(replay.batch_wall_s, 20.)
        self.assertEqual(original.pipeline_runtime_s_sum, 10.)
        self.assertEqual(original.stage_sum_s_sum, 3.)

    def test_runtime_duplicates_and_invented_composed_cost_are_rejected(self):
        data = self.observation()
        data['rows'].append(copy.deepcopy(data['rows'][0]))
        with self.assertRaisesRegex(ValueError, 'Repeated runtime'):
            runtime_tables(data)
        data = self.observation()
        data['rows'][0]['composed_no_reuse_cost_s'] = 16.
        with self.assertRaisesRegex(ValueError, 'Composed cost'):
            runtime_tables(data)


class FormalEvaluationTests(unittest.TestCase):
    """Synthetic formal evaluation tests; no real formal vectors or labels."""

    @classmethod
    def setUpClass(cls):
        from Code.experiments.sam3_backbone import evaluate_formal_v1
        cls.evaluation = evaluate_formal_v1

    def setUp(self):
        base = HERE.parents[2] / "scratch/sam3_contract_fixtures/formal_evaluation_tests"
        base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=base)
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def frame(self, ids, geoms, **fields):
        import geopandas as gpd
        return gpd.GeoDataFrame({"building_id": ids, "geometry": geoms, **fields}, crs=32618)

    def test_grouped_population_is_locked_even_when_its_representative_exits_original_roi(self):
        from shapely.geometry import box
        from Code.evaluation import prediction_grouping_view, prepare
        p = prepare(self.frame(["a", "b"], [box(0, 0, 10, 10), box(10, 0, 20, 10)]), "EPSG:32618", "building_id")
        roi = box(3, -1, 7, 11).union(box(13, -1, 17, 11))
        grouped, members, _, _ = prediction_grouping_view(p, roi)
        self.assertEqual(len(members), 2)
        self.assertFalse(roi.covers(grouped.geometry.iloc[0].representative_point()))
        record = {"method": "fixture", "area_f1": 1., "area_precision": 1., "area_recall": 1.,
                  "tp_area": 80., "fp_area": 0., "fn_area": 0., "global_iou": 1.}
        scored, matches, _ = self.evaluation.score_grouped_locked(grouped, p, record)
        self.assertEqual(scored["n_final_unique"], 1)
        self.assertEqual(scored["n_matched"], 1)
        self.assertAlmostEqual(scored["object_f1"], 2 / 3)
        self.assertFalse(scored["second_roi_selection"])
        self.assertEqual(scored["tp_area"], 80.)
        self.assertEqual(int(matches.object_status.eq("TP").sum()), 1)

    def test_identical_group_unions_preserve_member_aliases_after_scoring_deduplication(self):
        from shapely.geometry import box
        view = self.frame(["g0", "g1"], [box(0, 0, 1, 1)] * 2)
        view["_id"] = view.building_id
        mapping = pd.DataFrame({"member_id": ["m0", "m1"], "group_id": ["g0", "g1"]})
        scored, members, aliases = self.evaluation.group_deduplication(view, mapping)
        self.assertEqual(len(scored), 1)
        self.assertEqual(list(members.member_id), ["m0", "m1"])
        self.assertEqual(list(members.scoring_group_id), ["g0", "g0"])
        self.assertEqual(int(aliases.is_exact_group_alias.sum()), 1)

    def test_original_owner_filter_counts_missing_and_other_owner_without_reassignment(self):
        from shapely.geometry import box
        original = self.frame(["keep", "other", "missing"], [box(20, 0, 21, 1), box(0, 0, 1, 1), box(0, 0, 1, 1)],
                              owner_tile_id=["selected", "dev", None])
        fixture = self.root / "fixture.gpkg"
        fixture.touch()
        with patch.object(self.evaluation.gpd, "read_file", return_value=original):
            result = self.evaluation.read_vector(fixture, owner_tiles=["selected"])
        self.assertEqual(list(result.building_id), ["keep"])
        self.assertEqual(result.geometry.iloc[0].wkb, original.geometry.iloc[0].wkb)
        self.assertEqual(result.owner_tile_id.iloc[0], "selected")
        self.assertEqual(result.attrs["source_population_census"], {
            "source_population_n": 3, "missing_owner_excluded_n": 1, "outside_selected_owner_excluded_n": 1})

    def test_actual_replacement_diagnostic_keeps_original_tp_target_and_rejects_stale_uid(self):
        from shapely.geometry import box
        from Code.evaluation import prepare
        p = prepare(self.frame(["p", "stale"], [box(0, 0, 10, 10), box(40, 0, 50, 10)], source=["OSM"] * 2), "EPSG:32618", "building_id")
        t = prepare(self.frame(["g0", "g1", "g2"], [box(0, 0, 10, 10), box(20, 0, 30, 10), box(40, 0, 50, 10)]), "EPSG:32618", "building_id")
        n = prepare(self.frame(["sam"], [box(20, 0, 30, 10)], source=["DL"]), "EPSG:32618", "building_id")
        after = p.copy()
        after.loc[after.building_id.eq("p"), "geometry"] = box(20, 0, 30, 10)
        after["native_alternative_uid"] = "sam"
        raw = self.evaluation.matches_locked(p, t)
        matches = self.evaluation.matches_locked(after, t)
        stats, fixed, replacements = self.evaluation.fixed_diagnostics(after, p, n, t, box(-1, -1, 60, 12), raw, matches)
        self.assertEqual(len(replacements), 1)
        self.assertEqual(replacements.gt_id.iloc[0], "g0")
        self.assertEqual(replacements.anchor_kind.iloc[0], "original_raw_osm_tp_pair")
        self.assertEqual(replacements.original_positive_anchor_n.iloc[0], 1)
        self.assertEqual(replacements.iou_delta.iloc[0], -1.)
        self.assertEqual(stats["fixed_self_detected_n"], 1)
        lost = fixed.loc[fixed.osm_id.eq("p")].iloc[0]
        self.assertTrue(lost.lost_self_iou_detection)
        self.assertTrue(lost.lost_any_source_detection)
        self.assertTrue(lost.self_standard_match_lost)
        self.assertFalse(lost.true_deletion)

    def test_summary_and_late_queue_gate_use_complete_cases_without_evaluating_predictions(self):
        e = self.evaluation
        protocol, grouping = {"protocol_id": "synthetic"}, {"rule": "synthetic"}
        first = {"region": "Brooklyn", "method": "fixture", "role": "baseline", "vector_path": "not_read.gpkg"}
        late = {"region": "Brooklyn", "method": "he", "role": "prior_guided_late", "vector_path": "not_read_he.gpkg"}
        registry = pd.DataFrame([first, late])
        folder = self.root / "evaluation/Brooklyn/fixture"
        for truth in e.TRUTHS:
            for view in e.VIEWS:
                e.write_json(folder / truth / view / "metrics.json", first | {"truth": truth,
                    "prediction_view": view, "object_f1": .5, "area_f1": .8, "boundary_f1": .6})
        e.write_json(folder / "complete.json", {"status": "complete", "context": e.case_signature(protocol, grouping, first)})
        with patch.object(e, "load_region", side_effect=AssertionError("summary must not load predictions/GT")), \
             patch.object(e.canonical, "evaluate_frame", side_effect=AssertionError("summary must not evaluate")):
            frame, state = e.summarize(protocol, grouping, registry, self.root)
            gate = e.nonprior_barrier(protocol, grouping, registry, self.root)
        self.assertEqual(len(frame), 6)
        self.assertEqual(state["completed_cases_n"], 1)
        self.assertEqual(state["pending_cases_n"], 1)
        self.assertEqual(gate["status"], "pass")
        added = dict(first, method="new_baseline")
        gate = e.nonprior_barrier(protocol, grouping, pd.DataFrame([first, added, late]), self.root)
        self.assertEqual(gate["status"], "pending")
        self.assertEqual(gate["expected_cases_n"], 2)
        with self.assertRaisesRegex(ValueError, "different configuration"):
            e.complete_case(folder, e.case_signature(protocol, grouping, dict(first, role="main")))

    def test_region_populations_are_the_live_formal_split_counts(self):
        self.assertEqual(self.evaluation.REGION_N, {"Brooklyn": 120, "DanDong": 22, "GuangZhou": 11})

    def test_synthetic_case_saves_fresh_six_views_then_resumes_without_rescoring(self):
        from shapely.geometry import box
        from Code.evaluation import prepare
        e = self.evaluation
        prediction = self.frame(["a", "b"], [box(0, 0, 10, 10), box(10, 0, 20, 10)], source=["DL", "DL"])
        vector = self.root / "input.gpkg"
        prediction.to_file(vector, driver="GPKG", index=False)
        prior = prepare(self.frame(["p"], [box(0, 0, 10, 10)], source=["OSM"]), "EPSG:32618", "building_id")
        truth = prepare(self.frame(["g0", "g1"], list(prediction.geometry)), "EPSG:32618", "building_id")
        roi_frame = self.frame(["roi"], [box(-1, -1, 25, 15)])
        context = {"inputs": {"tiles": ["synthetic"]}, "roi_frame": roi_frame,
            "roi": roi_frame.geometry.iloc[0], "prior": prior, "native": prediction,
            "truths": {label: truth for label in e.TRUTHS}, "crs": "EPSG:32618"}
        protocol, grouping = {"protocol_id": "synthetic"}, {"rule": "synthetic"}
        row = {"region": "Brooklyn", "method": "fixture", "role": "baseline", "vector_path": str(vector),
               "fixed_prior_identity_diagnostics": "false", "requires_invariants": "false"}
        e.evaluate_case(protocol, grouping, row, self.root, context=context)
        folder = self.root / "evaluation/Brooklyn/fixture"
        self.assertTrue(e.complete_case(folder, e.case_signature(protocol, grouping, row)))
        for label in e.TRUTHS:
            single = e.read_json(folder / label / "single_instance/metrics.json")
            grouped = e.read_json(folder / label / "geometry_grouped_v1/metrics.json")
            self.assertEqual(single["truth"], label)
            self.assertEqual(single["phase"], "formal")
            self.assertEqual(single["n_final_unique"], 2)
            self.assertEqual(grouped["n_final_unique"], 1)
            self.assertEqual(single["area_f1"], grouped["area_f1"])
            group_boundary = pd.read_csv(folder / label / "geometry_grouped_v1/boundary.csv")
            self.assertEqual(set(group_boundary.n_final_unique), {1})
        with patch.object(e.canonical, "evaluate_frame", side_effect=AssertionError("completed case must not rerun")):
            e.evaluate_case(protocol, grouping, row, self.root, context=context)

    def test_boundary_tree_is_call_local_and_repeated_values_equal_legacy_body_exactly(self):
        import ast
        import inspect
        from shapely.geometry import Polygon, box
        boundary = self.evaluation.canonical.fusion.boundary
        p = self.frame(["p", "fp"], [Polygon(box(0, 0, 10, 10).exterior.coords,
            [box(3, 3, 7, 7).exterior.coords]), box(20, 0, 25, 5)])
        t = self.frame(["g"], [box(.2, 0, 10.2, 10)])
        p.attrs["preserve"] = {"source": "prediction"}
        t.attrs["preserve"] = {"source": "reference"}
        # Execute the unchanged historical arithmetic body without the new
        # finally cleanup, entirely in memory; no alternate metric formula.
        source = ast.parse(inspect.getsource(boundary.boundary_scores))
        function = source.body[0]
        block = next(node for node in function.body if isinstance(node, ast.Try))
        function.body = block.body
        namespace = boundary.__dict__.copy()
        exec(compile(ast.fix_missing_locations(source), "<legacy-boundary-body>", "exec"), namespace)
        legacy = namespace["boundary_scores"](p, t)
        self.assertIn("_boundary_segment_tree", p.attrs)
        self.assertIn("_boundary_segment_tree", t.attrs)
        for _ in range(3):
            result = boundary.boundary_scores(p, t)
            self.assertEqual(result, legacy)
            self.assertNotIn("_boundary_segment_tree", p.attrs)
            self.assertNotIn("_boundary_segment_tree", t.attrs)
            self.assertEqual(p.attrs["preserve"], {"source": "prediction"})
            self.assertEqual(t.attrs["preserve"], {"source": "reference"})

    def test_boundary_tree_cleanup_also_preserves_other_attrs_on_worker_exception(self):
        from shapely.geometry import box
        boundary = self.evaluation.canonical.fusion.boundary
        p = self.frame(["p"], [box(0, 0, 1, 1)])
        t = self.frame(["g"], [box(0, 0, 1, 1)])
        p.attrs["keep"], t.attrs["keep"] = "p", "t"
        def fail(xy, weights, target):
            target.attrs["_boundary_segment_tree"] = "temporary-worker-cache"
            raise RuntimeError("synthetic nearest-distance failure")
        with patch.object(boundary, "near_lengths", side_effect=fail), self.assertRaisesRegex(RuntimeError, "nearest-distance"):
            boundary.boundary_scores(p, t)
        self.assertEqual(p.attrs, {"keep": "p"})
        self.assertEqual(t.attrs, {"keep": "t"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
