"""Protocol tests: shared native identity, source selection and fixed cohorts."""
import sys
import unittest
import tempfile
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import MultiPolygon, Polygon, box

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from assemble_native_regions import (assemble_full_frame, assert_preserved_native_geometry, cohort_scores,
                                     empty_frame, fixed_cohorts, import_local, regional_simple_fusion,
                                     selected_metadata, shared_native_selection, stitch_osm,
                                     write_vectors)

ROOT = HERE.parents[2]
from Code.evaluation import PREDICTION_GROUPING_RULE, prediction_grouping_view
fusion = import_local("test_native_region_fusion", ROOT / "Paper/scripts/evaluate_fusion_controls_20261007.py")
CRS = "EPSG:32618"


def native(tile, identifiers, geometries, support=None):
    values = {"building_id": identifiers, "candidate_uid": identifiers, "source": ["DL"] * len(identifiers),
              "source_tile": [tile] * len(identifiers), "native_window_id": ["window0"] * len(identifiers),
              "geometry": geometries}
    if support is not None:
        values["valid_optical_support_ratio"] = support
    return gpd.GeoDataFrame(values, geometry="geometry", crs=CRS)


class NativeRegionTests(unittest.TestCase):
    def setUp(self):
        self.catalog = gpd.GeoDataFrame({"tile_id": ["t0", "t1", "t2"], "center_x": [0., 20., 40.],
                                         "center_y": [0., 0., 0.], "geometry": [box(-10, -10, 10, 10), box(10, -10, 30, 10), box(30, -10, 50, 10)]}, crs=CRS)
        self.region_roi = box(-100, -100, 100, 100)
        self.contexts = {tile: box(-100, -100, 100, 100) for tile in self.catalog.tile_id}

    def select(self, frames, tiles=None):
        return shared_native_selection(frames, self.contexts, self.catalog, self.region_roi, tiles or list(frames))


    def test_mixed_polygon_multi_holes_gpkg_roundtrip_preserves_exact_wkb(self):
        polygon = Polygon(box(0, 0, 10, 10).exterior.coords, [box(3, 3, 7, 7).exterior.coords])
        multipart = MultiPolygon([box(20, 0, 30, 10), box(40, 0, 50, 10)])
        frame = native("t0", ["polygon_hole", "multipolygon"], [polygon, multipart])
        base = (ROOT / "scratch/sam3_contract_fixtures").resolve()
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base, prefix="native_region_wkb_") as temporary:
            target = Path(temporary).resolve()
            self.assertTrue(target.is_relative_to(base))
            path = target / "mixed.gpkg"
            write_vectors(frame, path)
            restored = gpd.read_file(path)
            self.assertEqual(list(restored.geometry.geom_type), ["Polygon", "MultiPolygon"])
            self.assertEqual([g.wkb_hex for g in restored.geometry], [g.wkb_hex for g in frame.geometry])
            self.assertEqual(list(restored.building_id), list(frame.building_id))
            self.assertEqual(len(restored.geometry.iloc[0].interiors), 1)

    def test_read_only_import_disables_bytecode_and_restores_caller_setting(self):
        base = (ROOT / "scratch/sam3_contract_fixtures").resolve()
        base.mkdir(parents=True, exist_ok=True)
        previous = sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode = False
            with tempfile.TemporaryDirectory(dir=base, prefix="readonly_import_") as temporary:
                target = Path(temporary).resolve()
                self.assertTrue(target.is_relative_to(base))
                source = target / "fixture_module.py"
                source.write_text("VALUE = 123\n", encoding="utf-8")
                module = import_local("test_readonly_fixture_module", source)
                self.assertEqual(module.VALUE, 123)
                self.assertFalse(sys.dont_write_bytecode)
                self.assertFalse((target / "__pycache__").exists())
        finally:
            sys.dont_write_bytecode = previous

    def test_cross_tile_suppression_keeps_native_ids_and_same_tile_instances(self):
        frames = {"t0": native("t0", ["native_a", "native_b"], [box(0, 0, 10, 10)] * 2, [1., 1.]),
                  "t1": native("t1", ["native_c"], [box(.1, 0, 10.1, 10)], [1.])}
        selected, decisions = self.select(frames)
        self.assertEqual(set(selected.building_id), {"native_a", "native_b"})
        self.assertEqual(decisions.loc[decisions.building_id.eq("native_c"), "retained_uid"].iloc[0], "native_a")
        original = frames["t0"].set_index("building_id")
        self.assertTrue(all(r.geometry.equals(original.loc[r.building_id].geometry) for r in selected.itertuples()))
        reversed_frames = {"t1": frames["t1"], "t0": frames["t0"].iloc[::-1]}
        replay, _ = self.select(reversed_frames)
        self.assertEqual(list(selected.building_id), list(replay.building_id))
        self.assertEqual([g.wkb_hex for g in selected.geometry], [g.wkb_hex for g in replay.geometry])

    def test_greedy_suppression_does_not_join_transitive_chain(self):
        frames = {"t0": native("t0", ["a"], [box(0, 0, 10, 10)], [.9]),
                  "t1": native("t1", ["b"], [box(.5, 0, 10.5, 10)], [.8]),
                  "t2": native("t2", ["c"], [box(1, 0, 11, 10)], [.7])}
        selected, _ = self.select(frames)
        self.assertEqual(set(selected.building_id), {"a", "c"})

    def test_outside_phase_owner_excluded_and_missing_support_remains_unknown(self):
        selected, decisions = self.select({"t0": native("t0", ["outside", "unknown"], [box(39, 0, 41, 2), box(0, 0, 2, 2)])}, ["t0"])
        self.assertEqual(list(selected.building_id), ["unknown"])
        self.assertTrue(pd.isna(selected.iloc[0]["_support"]))
        self.assertFalse(selected.iloc[0]["_support_available"])
        self.assertEqual(decisions.loc[decisions.building_id.eq("outside"), "action"].iloc[0], "outside_selected_split_owner")

    def test_recorded_zero_support_rank_is_distinct_from_unknown(self):
        selected, _ = self.select({"t0": native("t0", ["unknown"], [box(0, 0, 10, 10)]),
                                   "t1": native("t1", ["measured_zero"], [box(.1, 0, 10.1, 10)], [0.])})
        self.assertEqual(list(selected.building_id), ["measured_zero"])
        with self.assertRaisesRegex(ValueError, "support must lie"):
            self.select({"t0": native("t0", ["invalid"], [box(0, 0, 10, 10)], [1.1])})

    def test_valid_empty_native_tiles_retain_explicit_empty_population(self):
        selected, _ = self.select({"t0": native("t0", [], [])})
        self.assertEqual(len(selected), 0)
        self.assertIn("source_tile", selected)
        self.assertIn("owner_tile_id", selected)

    def test_simple_fusion_preserves_ids_holes_and_prior_geometry(self):
        prior = gpd.GeoDataFrame({"building_id": ["osm0"], "source": ["OSM"], "geometry": [box(0, 0, 10, 10)]}, crs=CRS)
        holed = Polygon(box(20, 0, 30, 10).exterior.coords, [box(23, 3, 27, 7).exterior.coords])
        candidates = native("t0", ["touch", "positive_overlap", "hole"], [box(10, 0, 20, 10), box(9, 0, 19, 10), holed])
        combined, decisions = regional_simple_fusion(prior, candidates, fusion.overlap_fraction)
        self.assertEqual(set(combined.building_id), {"osm0", "touch", "hole"})
        indexed = combined.set_index("building_id")
        self.assertTrue(indexed.loc["osm0"].geometry.equals(prior.geometry.iloc[0]))
        self.assertTrue(indexed.loc["hole"].geometry.equals(holed))
        self.assertEqual(len(indexed.loc["hole"].geometry.interiors), 1)
        self.assertFalse(decisions.loc[decisions.candidate_uid.eq("positive_overlap"), "accepted"].iloc[0])

    def test_owner_deletion_and_supported_context_fallback_do_not_renumber_osm(self):
        prior = gpd.GeoDataFrame({"building_id": ["original_osm"], "source": ["OSM"], "owner_tile_id": ["t0"],
                                 "geometry": [box(0, 0, 10, 10)]}, crs=CRS)
        context_copy = prior.copy()
        context_copy["_edge_distance"] = 10.
        removed, audit = stitch_osm({"t0": empty_frame(CRS), "t1": context_copy}, prior, {}, ["t0", "t1"])
        self.assertEqual(len(removed), 0)
        self.assertEqual(audit.action.iloc[0], "respect_owner_deletion")
        retained, audit = stitch_osm({"t0": empty_frame(CRS), "t1": context_copy}, prior,
                                    {"t0": pd.DataFrame({"building_id": ["original_osm"], "reason": ["rpc_image_outside"]})}, ["t0", "t1"])
        self.assertEqual(list(retained.building_id), ["original_osm"])
        self.assertTrue(retained.geometry.iloc[0].equals(prior.geometry.iloc[0]))
        self.assertEqual(audit.action.iloc[0], "context_support_fallback")

    def test_fixed_cohorts_are_recomputed_for_roi_and_deleted_identity_iou_is_zero(self):
        prior = gpd.GeoDataFrame({"building_id": ["osm0"], "source": ["OSM"], "geometry": [box(0, 0, 10, 10)]}, crs=CRS)
        truth = gpd.GeoDataFrame({"building_id": ["gt0", "gt1"], "_id": ["gt0", "gt1"],
                                 "geometry": [box(0, 0, 10, 10), box(20, 0, 30, 10)]}, crs=CRS)
        baseline = pd.DataFrame({"prediction_id": ["osm0", None], "gt_id": ["gt0", "gt1"],
                                 "match_iou": [1., None], "object_status": ["TP", "FN"]})
        cohorts, pairs = fixed_cohorts(prior, truth, box(-1, -1, 31, 11), baseline, fusion.formal, fusion.overlap_fraction)
        self.assertEqual(set(cohorts.loc[cohorts.cohort.eq("M"), "gt_id"]), {"gt1"})
        frame = native("t1", ["native1"], [box(20, 0, 30, 10)])
        instances = pd.DataFrame({"prediction_id": ["native1", None], "gt_id": ["gt1", "gt0"],
                                  "match_iou": [1., None], "object_status": ["TP", "FN"], "prediction_source": ["DL", None]})
        completion, corrections, _ = cohort_scores(frame, frame, instances, cohorts, pairs, truth, region="fixture", method="full")
        self.assertEqual(completion["n_missing_truth"], 1)
        self.assertEqual(completion["n_missing_recovered"], 1)
        self.assertEqual(corrections.final_identity_iou.iloc[0], 0.)
        self.assertFalse(corrections.retained_identity.iloc[0])

    def test_full_assembly_rejects_native_candidate_not_in_registry(self):
        prior = gpd.GeoDataFrame({"building_id": ["osm0"], "source": ["OSM"], "owner_tile_id": ["t0"],
                                 "geometry": [box(0, 0, 10, 10)]}, crs=CRS)
        registry = native("t0", ["known"], [box(20, 0, 30, 10)])
        registry["owner_tile_id"] = "t0"
        with self.assertRaisesRegex(ValueError, "outside shared raw registry"):
            assemble_full_frame({"t0": native("t0", ["unlocked"], [box(20, 0, 30, 10)])}, registry, prior, self.contexts, {})

    def test_osm_only_geometry_route_checks_survivors_and_rejects_raw_wkb_change(self):
        registry = native("t0", ["a", "b"], [box(0, 0, 10, 10), box(20, 0, 30, 10)])
        survivors = registry.iloc[[1]].copy()
        verified = assert_preserved_native_geometry(survivors, registry)
        self.assertEqual(verified["surviving_native_n"], 1)
        modified = survivors.copy()
        modified.geometry = [box(20.01, 0, 30.01, 10)]
        with self.assertRaisesRegex(ValueError, "modified surviving native raw WKB"):
            assert_preserved_native_geometry(modified, registry)

    def test_development_and_formal_membership_cannot_be_mixed(self):
        metadata = pd.DataFrame({"tile_id": ["dev", "formal"], "split": ["brooklyn_dev", "brooklyn_test"], "region": ["Brooklyn"] * 2})
        with self.assertRaisesRegex(ValueError, "outside the selected phase"):
            selected_metadata(metadata, "development", tiles=["formal"])
        selected, _, incomplete = selected_metadata(metadata, "development")
        self.assertEqual(list(selected.tile_id), ["dev"])
        self.assertFalse(incomplete)


class PredictionGroupingTests(unittest.TestCase):
    """Synthetic evaluation views must not alter models, membership or coverage."""

    def frame(self, geometries, identifiers=None):
        identifiers = identifiers or [f"p{i:02d}" for i in range(len(geometries))]
        return gpd.GeoDataFrame({"building_id": identifiers, "geometry": geometries}, crs=CRS)

    def group(self, frame, roi=None):
        return prediction_grouping_view(frame, box(-500, -500, 500, 500) if roi is None else roi)

    def test_shared_wall_groups_but_point_touch_and_positive_gap_do_not(self):
        frame = self.frame([box(0, 0, 10, 10), box(10, 0, 20, 10),
                            box(20, 10, 30, 20), box(30.001, 10, 40, 20)])
        view, members, edges, census = self.group(frame)
        self.assertEqual(sorted(view.n_members), [1, 1, 2])
        self.assertEqual(census["group_size_distribution"], {"1": 2, "2": 1})
        self.assertEqual(edges.accepted.sum(), 1)
        point_edge = edges.loc[edges.member_a.eq("p01") & edges.member_b.eq("p02")].iloc[0]
        self.assertEqual(point_edge.reason, "insufficient_contact_or_overlap")
        self.assertEqual(len(members), 4)
        self.assertTrue(view.geometry.union_all().equals(frame.geometry.union_all()))

    def test_containment_and_holes_preserve_union_without_filling_uncovered_courtyard(self):
        shell = Polygon(box(0, 0, 20, 20).exterior.coords, [box(8, 8, 12, 12).exterior.coords])
        frame = self.frame([shell, box(1, 1, 5, 5), box(9, 9, 11, 11)])
        view, _, _, _ = self.group(frame)
        self.assertEqual(sorted(view.n_members), [1, 2])
        grouped_shell = view.loc[view.n_members.eq(2)].geometry.iloc[0]
        self.assertEqual(len(grouped_shell.interiors), 1)
        self.assertTrue(grouped_shell.equals(shell))
        self.assertTrue(view.geometry.union_all().equals(frame.geometry.union_all()))

    def test_small_positive_overlap_without_shared_wall_is_not_a_group_edge(self):
        frame = self.frame([box(0, 0, 10, 10), box(9.5, .5, 19.5, 10.5)])
        view, _, edges, _ = self.group(frame)
        self.assertEqual(len(view), 2)
        self.assertEqual(edges.contact_m.iloc[0], 0.)
        self.assertLess(edges.overlap_fraction.iloc[0], .10)

    def test_transitive_chain_obeys_member_cap_and_oversized_singletons_are_retained(self):
        chain = self.frame([box(2 * i, 0, 2 * i + 2, 2) for i in range(9)])
        view, members, edges, census = self.group(chain)
        self.assertEqual(sorted(view.n_members), [1, 8])
        self.assertEqual(census["maximum_group_size"], 8)
        self.assertTrue(edges.reason.str.contains("max_parts").any())
        self.assertEqual(len(members), 9)
        large = self.frame([box(0, 0, 100, 100)])
        large_view, _, _, _ = self.group(large)
        self.assertEqual(large_view.geometry.iloc[0].wkb_hex, large.geometry.iloc[0].wkb_hex)

    def test_aggregate_area_and_span_caps_prevent_unbounded_street_chains(self):
        area_view, _, area_edges, _ = self.group(self.frame([box(0, 0, 40, 40), box(40, 0, 80, 40)]))
        self.assertEqual(len(area_view), 2)
        self.assertIn("max_area_m2", area_edges.reason.iloc[0])
        span_view, _, span_edges, _ = self.group(self.frame([box(0, 0, 30, 10), box(30, 0, 60, 10), box(60, 0, 90, 10)]))
        self.assertEqual(sorted(span_view.n_members), [1, 2])
        self.assertTrue(span_edges.reason.str.contains("max_span_m").any())

    def test_membership_locked_before_grouping_without_roi_clipping_or_owner_partition(self):
        frame = self.frame([box(0, 0, 10, 10), box(10, 0, 20, 10)])
        frame["owner_tile_id"] = ["left", "right"]
        view, members, _, census = self.group(frame, box(-1, -1, 9, 11))
        self.assertEqual(list(members.member_id), ["p00"])
        self.assertEqual(view.geometry.iloc[0].bounds, (0., 0., 10., 10.))
        self.assertEqual(census["roi_excluded_n"], 1)
        self.assertFalse(census["second_roi_selection_permitted"])
        joined, _, _, _ = self.group(frame)
        self.assertEqual(list(joined.n_members), [2])

    def test_order_and_source_height_owner_attributes_cannot_change_groups_or_inputs(self):
        frame = self.frame([box(0, 0, 10, 10), box(10, 0, 20, 10), box(50, 0, 60, 10)],
                           ["z|id", "a\"id", "雪"])
        frame["source"] = ["OSM", "DL", "other"]
        frame["owner_tile_id"] = ["one", "two", "three"]
        frame["Elevation"] = [0., 1000., np.nan]
        original = frame.copy(deep=True)
        first = self.group(frame)
        changed = frame.iloc[::-1].copy()
        changed["source"], changed["owner_tile_id"], changed["Elevation"] = "all", "same", -9999.
        second = self.group(changed)
        self.assertEqual(list(first[0].building_id), list(second[0].building_id))
        self.assertEqual(list(first[0].geometry.to_wkb()), list(second[0].geometry.to_wkb()))
        pd.testing.assert_frame_equal(first[1], second[1])
        pd.testing.assert_frame_equal(frame, original)
        for row in first[0].itertuples():
            self.assertEqual(json.loads(row.member_ids_json), sorted(json.loads(row.member_ids_json)))

    def test_exact_duplicate_aliases_preserve_all_eligible_explicit_ids(self):
        frame = self.frame([box(0, 0, 10, 10)] * 2 + [box(10, 0, 20, 10)], ["z", "a", "b"])
        view, members, _, census = self.group(frame)
        self.assertEqual(list(view.n_members), [2])
        by_id = members.set_index("member_id")
        self.assertEqual(by_id.loc["z", "canonical_member_id"], "a")
        self.assertTrue(by_id.loc["z", "is_exact_alias"])
        self.assertEqual(census["roi_eligible_n"], 3)
        self.assertEqual(census["canonical_member_n"], 2)
        self.assertEqual(census["exact_alias_n"], 1)

    def test_touching_multipart_join_rejected_without_splitting_original_object(self):
        original = MultiPolygon([box(0, 0, 10, 10), box(20, 10, 30, 20)])
        # The new group would have components meeting only at (20, 10).
        frame = self.frame([original, box(10, 0, 20, 10)])
        view, _, edges, _ = self.group(frame)
        self.assertEqual(len(view), 2)
        self.assertIn("touching_components", edges.reason.iloc[0])
        self.assertTrue(any(geometry.wkb_hex == original.wkb_hex for geometry in view.geometry))

    def test_empty_population_and_declared_protocol_constants(self):
        empty = self.frame([])
        view, members, edges, census = self.group(empty)
        self.assertEqual((len(view), len(members), len(edges)), (0, 0, 0))
        self.assertEqual(census["maximum_group_size"], 0)
        protocol = json.loads((ROOT / "configs/sam3_backbone/prediction_grouping_evaluation_v1.json").read_text(encoding="utf-8"))
        self.assertEqual(protocol["rule"], PREDICTION_GROUPING_RULE)
        self.assertFalse(protocol["allow_formal_execution_now"])
        self.assertFalse(protocol["reference_used_for_rule_design_or_grouping"])
        with self.assertRaisesRegex(ValueError, "explicit stable"):
            prediction_grouping_view(self.frame([box(0, 0, 1, 1)]), box(-1, -1, 2, 2), id_field=None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
