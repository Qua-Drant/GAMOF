"""Select native regional membership, then assemble and score shared-cache routes.

All selection precedes truth access. Native UIDs and original OSM identities
survive owner selection and cross-tile duplicate suppression. Full GAMOF must
consume the exported whitelist before its quality/geometry stages. Frozen M1
spur and branch functions are imported read-only, never their batch entrypoints.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import platform
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[3]
import sys
sys.path.insert(0, str(ROOT))
from Code.experiment import require_output_path

sys.path.insert(0, str(ROOT))
from Code.evaluation import prepare, match_pairs
from Code.geometry import validate_buildings, write_native_gpkg
from Code.metrics import area_metrics
from Code.native_candidates import json_finite

WHITELIST_SCHEMA = "gamof-native-candidate-whitelist-v1"
REGISTRY_SCHEMA = "gamof-native-region-registry-v1"
SUPPORT_FAILURES = {"rpc_image_outside", "window_outside_dsm", "dsm_window_nodata",
                    "small_window", "image_gradient_nodata", "no_initial_mask_pixels"}
MODEL_KEYS = ("name", "source_commit")
MAIN_METHODS = ("M0", "sam3_native", "osm_plus_sam3_native", "gamof_sam3_precleanup",
                "gamof_sam3_no_branch", "gamof_sam3_no_spur", "gamof_sam3_full",
                "osm_geometry_only_preserve_sam3")


def import_local(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(json_finite(value), indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")




def write_vectors(frame, path):
    """GeoPackage allows mixed native types; never promote Polygon to Multi.

    Native UID and original WKB describe the actual geometries, so driver defaults
    must not change their type or coordinates on export.
    """
    write_native_gpkg(frame, path, layer="buildings", verify=True)






def empty_frame(crs, columns=None):
    fields = list(dict.fromkeys([*([] if columns is None else list(columns)), "building_id", "source", "geometry"]))
    return gpd.GeoDataFrame({c: [] for c in fields}, geometry="geometry", crs=crs)


def owner_for_geometry(geometry, catalog, region_roi):
    point = geometry.representative_point()
    if not region_roi.covers(point):
        return None
    centers = catalog[["center_x", "center_y"]].to_numpy(float)
    index = int(np.argmin(np.square(centers - [point.x, point.y]).sum(axis=1)))
    return str(catalog.iloc[index].tile_id)


def support_fields(frame):
    """Unknown support remains NA. A zero is used only when actually recorded."""
    if "valid_optical_support_ratio" in frame:
        support = pd.to_numeric(frame.valid_optical_support_ratio, errors="coerce")
        invalid = support.notna() & (~np.isfinite(support) | ~support.between(0, 1))
        if invalid.any():
            raise ValueError("Recorded valid optical support must lie in [0,1]")
    else:
        support = pd.Series(np.nan, index=frame.index, dtype=float)
    result = frame.copy()
    result["_support"] = support
    result["_support_available"] = support.notna()
    return result


def shared_native_selection(tile_frames, contexts, catalog, region_roi, selected_tiles):
    """Frozen near-duplicate predicates, restricted to different source tiles.

    Cross-window selection already occurred in the locked adapter. Within-tile
    native IDs remain separate. Greedy comparisons use only retained survivors;
    discarded objects never join a transitive union. No geometry is changed.
    """
    selected = set(map(str, selected_tiles))
    rows, decisions = [], []
    crs = catalog.crs
    for tile in sorted(tile_frames):
        frame = tile_frames[tile].to_crs(crs).copy()
        validate_buildings(frame)
        if "candidate_uid" not in frame or not frame.candidate_uid.astype(str).eq(frame.building_id.astype(str)).all():
            raise ValueError(f"{tile}: native candidate UID differs from building identity")
        if len(frame) and ("source_tile" not in frame or not frame.source_tile.astype(str).eq(tile).all()):
            raise ValueError(f"{tile}: native source tile provenance differs")
        if not frame.source.eq("DL").all():
            raise ValueError("Common standalone contains a non-native source")
        frame = support_fields(frame)
        frame["_run_tile"] = tile
        frame["_edge_distance"] = frame.geometry.representative_point().map(lambda p: p.distance(contexts[tile].boundary))
        frame["owner_tile_id"] = frame.geometry.map(lambda g: owner_for_geometry(g, catalog, region_roi))
        for _, row in frame.iterrows():
            owner = row.owner_tile_id
            if owner is not None and owner not in selected:
                decisions.append({"building_id": row.building_id, "source_tile": tile, "owner_tile_id": owner,
                                  "action": "outside_selected_split_owner", "retained_uid": None})
            else:
                row = row.copy()
                row["common_owner_action"] = "owner" if owner == tile else "context_support_fallback"
                rows.append(row)
    result = (gpd.GeoDataFrame(rows, geometry="geometry", crs=crs) if rows else
              empty_frame(crs, ["candidate_uid", "source_tile", "owner_tile_id", "_support",
                                "_support_available", "_run_tile", "_edge_distance"]))
    if result.building_id.astype(str).duplicated().any():
        raise ValueError("Native UID repeated across tile cache products")
    if len(result):
        result = result.sort_values(["_support", "_edge_distance", "building_id"],
                                    ascending=[False, False, True], na_position="last", kind="stable")
    kept = []
    # Dynamic index over centroid cells bounds comparisons without changing the
    # exact predicates or retained-survivor order from the frozen greedy rule.
    cells = {}
    for _, row in result.iterrows():
        centroid = row.geometry.centroid
        cell = (int(np.floor(centroid.x / 2)), int(np.floor(centroid.y / 2)))
        near = set()
        for x in range(cell[0] - 1, cell[0] + 2):
            for y in range(cell[1] - 1, cell[1] + 2):
                near.update(cells.get((x, y), []))
        duplicate, overlap_iou = None, None
        for previous_index in sorted(near):
            previous = kept[previous_index]
            if row.source_tile == previous.source_tile:
                continue
            a, b = row.geometry, previous.geometry
            if a.centroid.distance(b.centroid) > 2 or min(a.area, b.area) / max(a.area, b.area) < .8:
                continue
            overlap = a.intersection(b).area
            iou = overlap / (a.area + b.area - overlap)
            if iou >= .9:
                duplicate, overlap_iou = previous.building_id, iou
                break
        decisions.append({"building_id": row.building_id, "source_tile": row.source_tile,
                          "owner_tile_id": row.owner_tile_id,
                          "action": "cross_tile_near_duplicate" if duplicate else row.common_owner_action,
                          "retained_uid": duplicate or row.building_id,
                          "iou_to_retained": overlap_iou, "support_available": bool(row._support_available),
                          "recorded_support": row._support, "context_edge_distance_m": row._edge_distance})
        if duplicate is None:
            cells.setdefault(cell, []).append(len(kept))
            kept.append(row)
    frame = (gpd.GeoDataFrame(kept, geometry="geometry", crs=crs) if kept else empty_frame(crs, result.columns))
    frame = frame.sort_values("building_id", kind="stable").reset_index(drop=True)
    return frame, pd.DataFrame(decisions)


def regional_simple_fusion(prior, native, overlap_function):
    """Positive-area exclusion against one unchanged regional selected prior."""
    fractions = overlap_function(native, prior)
    kept = native.loc[fractions <= 0].copy()
    combined = gpd.GeoDataFrame(pd.concat([prior, kept], ignore_index=True), geometry="geometry", crs=prior.crs)
    validate_buildings(combined)
    original = prior.set_index("building_id")
    preserved = combined.loc[combined.source.eq("OSM")].set_index("building_id")
    assert set(original.index) == set(preserved.index)
    assert all(original.loc[uid].geometry.equals(preserved.loc[uid].geometry) for uid in original.index)
    decisions = pd.DataFrame({"candidate_uid": native.building_id, "original_osm_overlap_fraction": fractions,
                              "accepted": fractions <= 0})
    return combined, decisions


def stitch_osm(tile_frames, prior, diagnostics, selected_tiles):
    """OSM identity ownership + explicit deletion/fallback, without renumbering."""
    prior_by_id = prior.set_index("building_id")
    rows, decisions = [], []
    selected = set(selected_tiles)
    for tile, frame in tile_frames.items():
        subset = support_fields(frame.loc[frame.source.eq("OSM")].copy())
        subset["_run_tile"] = tile
        rows.extend([r for _, r in subset.iterrows()])
    allrows = gpd.GeoDataFrame(rows, geometry="geometry", crs=prior.crs) if rows else empty_frame(prior.crs)
    chosen = []
    for uid, original in prior_by_id.iterrows():
        group = allrows.loc[allrows.building_id.astype(str).eq(str(uid))]
        owner = str(original.owner_tile_id) if pd.notna(original.owner_tile_id) and str(original.owner_tile_id) else None
        preferred = group.loc[group._run_tile.eq(owner)] if len(group) else group
        owner_diag = diagnostics.get(owner, pd.DataFrame())
        reason_rows = owner_diag.loc[owner_diag.building_id.astype(str).eq(str(uid))] if len(owner_diag) and "building_id" in owner_diag else pd.DataFrame()
        failures = set(reason_rows.reason.dropna().astype(str)) & SUPPORT_FAILURES if len(reason_rows) and "reason" in reason_rows else set()
        if len(preferred):
            pool, action = preferred, "owner"
        elif owner in selected and not failures:
            decisions.append({"building_id": uid, "source": "OSM", "owner_tile_id": owner,
                              "action": "respect_owner_deletion", "support_failure_reasons": []})
            continue
        elif len(group):
            pool, action = group, "context_support_fallback"
        else:
            decisions.append({"building_id": uid, "source": "OSM", "owner_tile_id": owner,
                              "action": "missing_all_contexts", "support_failure_reasons": sorted(failures)})
            continue
        row = pool.sort_values(["_support", "_edge_distance", "_run_tile"], ascending=[False, False, True],
                               na_position="last", kind="stable").iloc[0].copy()
        row["owner_tile_id"] = owner
        chosen.append(row)
        decisions.append({"building_id": uid, "source": "OSM", "owner_tile_id": owner,
                          "action": action, "selected_tile": row._run_tile,
                          "support_failure_reasons": sorted(failures)})
    result = gpd.GeoDataFrame(chosen, geometry="geometry", crs=prior.crs) if chosen else empty_frame(prior.crs, allrows.columns)
    return result.reset_index(drop=True), pd.DataFrame(decisions)


def assemble_full_frame(tile_frames, registry, prior, contexts, diagnostics):
    prepared = {}
    known = registry.set_index("building_id")
    allowed = set(known.index.astype(str))
    for tile, frame in tile_frames.items():
        validate_buildings(frame)
        if not frame.source.isin(["OSM", "DL"]).all():
            raise ValueError("Unknown full pipeline source class")
        frame = frame.copy()
        frame["_edge_distance"] = frame.geometry.representative_point().map(lambda p: p.distance(contexts[tile].boundary))
        frame["_run_tile"] = tile
        additions = frame.loc[frame.source.eq("DL")]
        if not set(additions.building_id.astype(str)) <= allowed:
            raise ValueError(f"{tile}: full GAMOF contains a candidate outside shared raw registry")
        for _, row in additions.iterrows():
            if str(known.loc[str(row.building_id)].source_tile) != tile:
                raise ValueError("Native candidate moved between source tile identities")
            if "candidate_uid" not in row or str(row.candidate_uid) != str(row.building_id):
                raise ValueError("Full GAMOF lost the native candidate identity")
        prepared[tile] = frame
    osm, decisions = stitch_osm(prepared, prior, diagnostics, prepared.keys())
    native_rows = []
    for tile, frame in prepared.items():
        for _, row in frame.loc[frame.source.eq("DL")].iterrows():
            row = row.copy()
            row["owner_tile_id"] = known.loc[str(row.building_id)].owner_tile_id
            row["common_original_geometry_wkb"] = known.loc[str(row.building_id)].geometry.wkb_hex
            native_rows.append(row)
    native = gpd.GeoDataFrame(native_rows, geometry="geometry", crs=prior.crs) if native_rows else empty_frame(prior.crs, registry.columns)
    result = gpd.GeoDataFrame(pd.concat([osm, native], ignore_index=True), geometry="geometry", crs=prior.crs)
    result = result.sort_values(["source", "building_id"], kind="stable").reset_index(drop=True)
    validate_buildings(result)
    return result, decisions


def assert_preserved_native_geometry(frame, registry):
    """Surviving additions may be screened, but their locked raw WKB must stay."""
    original = registry.set_index("building_id")
    for row in frame.loc[frame.source.eq("DL")].itertuples():
        uid = str(row.building_id)
        if uid not in original.index or row.geometry.wkb_hex != original.loc[uid].geometry.wkb_hex:
            raise ValueError(f"OSM-only geometry route modified surviving native raw WKB: {uid}")
    return {"surviving_native_n": int(frame.source.eq("DL").sum()), "raw_wkb_preserved": True}


def fixed_cohorts(prior, truth, roi, baseline_instances, formal_function, overlap_function):
    references = formal_function(truth, roi)
    cover = overlap_function(references, prior)
    initial_tp_ids = set(baseline_instances.loc[baseline_instances.object_status.eq("TP"), "gt_id"])
    cohorts = pd.DataFrame({"gt_id": references._id, "original_osm_coverage": cover})
    cohorts["cohort"] = ["M" if value < .1 else "U" if value < .5 or uid not in initial_tp_ids else "E"
                         for uid, value in zip(cohorts.gt_id, cover)]
    initial = baseline_instances.loc[baseline_instances.object_status.eq("TP"), ["prediction_id", "gt_id", "match_iou"]].copy()
    return cohorts, initial


def cohort_scores(frame, formal_pred, instances, cohorts, initial_pairs, truth, *, region, method):
    missing = set(cohorts.loc[cohorts.cohort.eq("M"), "gt_id"])
    additions = formal_pred.loc[formal_pred.source.eq("DL")]
    tp = instances.loc[instances.object_status.eq("TP")]
    added_tp = tp.loc[tp.prediction_source.eq("DL")]
    recovered = set(added_tp.gt_id) & missing
    all_recovered = set(tp.gt_id) & missing
    count = len(additions)
    completion = {"region": region, "method": method, "n_new": count, "n_new_matched": len(added_tp),
                  "n_missing_truth": len(missing), "n_missing_recovered": len(recovered),
                  "all_source_missing_recovered": len(all_recovered),
                  "new_precision": len(added_tp) / count if count else None,
                  "missing_precision": len(recovered) / count if count else None,
                  "missing_recall": len(recovered) / len(missing) if missing else None,
                  "missing_f1": 2 * len(recovered) / (count + len(missing)) if count + len(missing) else None}
    pred_by_id, truth_by_id = frame.set_index("building_id"), truth.set_index("_id")
    corrections = []
    for pair in initial_pairs.itertuples():
        uid, gt_id = str(pair.prediction_id), str(pair.gt_id)
        retained = uid in pred_by_id.index
        reference = truth_by_id.loc[gt_id].geometry
        if retained:
            prediction = pred_by_id.loc[uid].geometry
            intersection = prediction.intersection(reference).area
            final_iou = intersection / (prediction.area + reference.area - intersection)
        else:
            final_iou = 0.
        corrections.append({"region": region, "method": method, "osm_id": uid, "gt_id": gt_id,
                            "retained_identity": retained, "baseline_iou": float(pair.match_iou),
                            "final_identity_iou": final_iou, "initial_reference_detected": gt_id in set(tp.gt_id)})
    matches = added_tp.loc[:, ["prediction_id", "gt_id", "match_iou"]].copy()
    matches["fixed_missing"] = matches.gt_id.isin(missing)
    return completion, pd.DataFrame(corrections), matches


def source_summary(frame, formal_frame, instances, *, region, method):
    rows = []
    for source in ("OSM", "DL"):
        population = formal_frame.loc[formal_frame.source.eq(source)]
        matched = instances.loc[instances.object_status.eq("TP") & instances.prediction_source.eq(source)]
        rows.append({"region": region, "method": method, "source": source,
                     "all_identity_n": int(frame.source.eq(source).sum()), "formal_objects_n": len(population),
                     "matched_objects_n": len(matched), "false_positive_objects_n": len(population) - len(matched),
                     "precision": len(matched) / len(population) if len(population) else None})
    return rows


def identity_transition(before, after, *, region, previous, method):
    a, b = before.set_index("building_id"), after.set_index("building_id")
    rows = []
    for uid in sorted(set(a.index.astype(str)) | set(b.index.astype(str))):
        old, new = uid in a.index, uid in b.index
        source = str(a.loc[uid].source if old else b.loc[uid].source)
        changed = old and new and not a.loc[uid].geometry.equals(b.loc[uid].geometry)
        rows.append({"region": region, "previous_method": previous, "method": method, "building_id": uid,
                     "source": source, "action": "removed" if not new else "added" if not old else "changed" if changed else "unchanged",
                     "geometry_before_wkb": a.loc[uid].geometry.wkb_hex if old else None,
                     "geometry_after_wkb": b.loc[uid].geometry.wkb_hex if new else None})
    return rows


def fresh_area(frame, truth_union, roi):
    """Use canonical per-polygon ROI clipping before prediction/truth unions.

    Current callers pass the original truth GeoDataFrame. A single historical
    truth-union geometry remains accepted for older output-analysis helpers.
    Source geometries, object IDs and matching populations are not changed.
    """
    truth_frame = truth_union if isinstance(truth_union, gpd.GeoDataFrame) else gpd.GeoDataFrame(
        geometry=[truth_union], crs=frame.crs)
    roi_frame = roi if isinstance(roi, gpd.GeoDataFrame) else gpd.GeoDataFrame(
        geometry=[roi], crs=frame.crs)
    return area_metrics(frame, truth_frame, crs=str(frame.crs), coverage=roi_frame, _prepared=True)


def selected_metadata(metadata, phase, regions=None, tiles=None, allow_incomplete=False):
    selection = metadata.loc[metadata.split.eq("brooklyn_dev") if phase == "development" else ~metadata.split.eq("brooklyn_dev")].copy()
    if regions:
        selection = selection.loc[selection.region.isin(regions)]
    expected = selection.copy()
    if tiles:
        if not set(tiles) <= set(selection.tile_id):
            raise ValueError("Requested tiles are outside the selected phase/region")
        selection = selection.loc[selection.tile_id.isin(tiles)]
    incomplete = set(selection.tile_id) != set(expected.tile_id)
    if incomplete and (phase != "development" or not allow_incomplete):
        raise ValueError("Incomplete tile set requires explicit development --allow-incomplete")
    if selection.empty:
        raise ValueError("No phase tiles selected")
    return selection.sort_values("tile_id").reset_index(drop=True), expected, incomplete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "Dataset")
    parser.add_argument("--truth-root", type=Path, default=ROOT / "results/study_20260929/truth")
    parser.add_argument("--release-root", type=Path, default=ROOT / "results/M1_final_20260930")
    parser.add_argument("--common-root", "--tile-output-root", dest="common_root", type=Path, required=True)
    parser.add_argument("--full-root", type=Path)
    parser.add_argument("--full-route", choices=["gamof_sam3", "osm_geometry_only_preserve_sam3"], default="gamof_sam3")
    parser.add_argument("--preserve-native-geometry", action="store_true",
                        help="Explicit OSM-only geometry route; skip both DL final cleanups and verify surviving raw WKB")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=["development", "test"], default="development")
    parser.add_argument("--regions", nargs="+")
    parser.add_argument("--tiles", nargs="+")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--registry-only", "--lock-only", dest="lock_only", action="store_true")
    parser.add_argument("--truth-layers", nargs="+", choices=["T_auto", "T_part", "T_existing"], default=["T_auto"])
    parser.add_argument("--with-boundaries", action="store_true")
    parser.add_argument("--stage-layers", nargs="*", default=["completed", "registered", "refined"])
    args = parser.parse_args()
    protocol = json.loads((ROOT / "configs/sam3_backbone/protocol_prospective_v1.json").read_text(encoding="utf8"))
    population = protocol["owner_population"]
    if population["scope"] != "original_selected_phase_owner":
        raise ValueError("Current experiments require the original selected-owner prior")
    if args.preserve_native_geometry:
        args.full_route = "osm_geometry_only_preserve_sam3"
    dataset, common_root, output = args.dataset_root.resolve(), args.common_root.resolve(), args.output.resolve()
    output = require_output_path(output, inputs=[common_root, dataset, args.truth_root, args.release_root]
                                 + ([args.full_root] if args.full_root else []), allow_existing=False)
    if output == common_root or (args.full_root and output == args.full_root.resolve()):
        raise ValueError("Regional outputs must be separate from immutable tile route inputs")
    previous_path = next((p for p in [output / "evaluation_metadata.json", output / "evaluation_audit.json"] if p.is_file()), None)
    if previous_path is not None:
        previous_audit = json.loads(previous_path.read_text(encoding="utf-8"))
        if previous_audit.get("status") == "pass":
            raise ValueError("Completed regional result exists; use a new independent output version")
    if args.phase == "test" and args.allow_incomplete:
        raise ValueError("Formal assembly cannot be incomplete")
    if args.phase == "test" and not args.lock_only and set(args.truth_layers) != {"T_auto", "T_part", "T_existing"}:
        raise ValueError("Formal comparison must include all three predeclared truth layers")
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
    register_dataset = register
    metadata_path = dataset / "metadata.csv"
    register(metadata_path)
    metadata = pd.read_csv(metadata_path, dtype={"tile_id": str, "split": str})
    selected, expected, incomplete = selected_metadata(metadata, args.phase, args.regions, args.tiles, args.allow_incomplete)
    if args.phase == "test" and selected.groupby("region").size().to_dict() != {r: population["expected_tiles_by_region"][r] for r in selected.region.unique()}:
        raise ValueError("Formal selected-owner tile population differs from protocol")
    if args.phase == "test" and any(set(group.tile_id) != set(protocol["formal_tiles_by_region"][region])
                                     for region, group in selected.groupby("region")):
        raise ValueError("Formal selected-owner tile identities differ from protocol")
    release = args.release_root.resolve()
    audit = {"status": "running", "phase": args.phase, "incomplete_engineering_subset": incomplete,
             "common_root": str(common_root), "full_root": str(args.full_root.resolve()) if args.full_root else None,
             "full_route": args.full_route,
             "selected_tiles": list(selected.tile_id), "expected_phase_tiles": list(expected.tile_id),
             "started_utc": datetime.now(timezone.utc).isoformat(),
             "environment": {"python": sys.version, "platform": platform.platform(), "geopandas": gpd.__version__, "shapely": shapely.__version__}}
    for path in [Path(__file__), ROOT / "Code/evaluation.py", ROOT / "Code/geometry.py",
                 ROOT / "Code/native_candidates.py", ROOT / "Code/metrics.py"]:
        register(path)
    protocol = {"phase": args.phase, "selected_tiles": list(selected.tile_id), "regions": list(selected.region.unique()),
                "owner": "raw representative point, nearest immutable region ownership centre; outside selected owner dropped",
                "within_tile": "locked adapter window dedup; preserve distinct native UIDs",
                "cross_tile": {"centroid_distance_max_m": 2., "area_ratio_min": .8, "iou_min": .9,
                               "order": "recorded optical support descending (missing last), context edge distance descending, UID ascending",
                               "different_source_tiles_only": True, "transitive_union": False, "geometry_change": "none"}}
    whitelist = {"schema_version": WHITELIST_SCHEMA, "purpose": "shared raw region owner and cross-tile native candidate lock",
                 "tiles": {tile: [] for tile in selected.tile_id}, "selection_protocol": protocol}
    region_inputs, model_lock = {}, None
    for region, tile_group in selected.groupby("region", sort=False):
        crs = tile_group.crs.iloc[0]
        catalog_path = dataset / "regions" / region / "ownership.gpkg"
        register_dataset(catalog_path)
        catalog = gpd.read_file(catalog_path).to_crs(crs)
        region_roi_path = dataset / "regions" / region / "roi.gpkg"
        register_dataset(region_roi_path)
        region_roi = gpd.read_file(region_roi_path).to_crs(crs).geometry.union_all()
        split_path = dataset / "regions" / region / "split_regions.gpkg"
        register_dataset(split_path)
        splits = gpd.read_file(split_path).to_crs(crs)
        selected_splits = splits.loc[splits["split"].isin(tile_group.split.unique())]
        coverages, contexts, tile_frames, provenances = [], {}, {}, {}
        for tile in tile_group.itertuples():
            tile_dir = dataset / tile.dataset_path
            coverage_path, extent_path = tile_dir / "coverage.gpkg", tile_dir / "processing_extent.gpkg"
            register_dataset(coverage_path); register_dataset(extent_path)
            coverages.append(gpd.read_file(coverage_path).to_crs(crs))
            contexts[tile.tile_id] = gpd.read_file(extent_path).to_crs(crs).geometry.union_all()
            frame_path = common_root / tile.tile_id / "common/sam3_standalone.gpkg"
            provenance_path = frame_path.parent / "native_candidate_provenance.json"
            state_path = common_root / tile.tile_id / "status.json"
            for path in [frame_path, provenance_path, state_path]:
                register(path)
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("state") not in {"interface_complete", "tile_development_complete"}:
                raise ValueError(f"{tile.tile_id}: common mapping route not complete")
            frame = gpd.read_file(frame_path).to_crs(crs)
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            cache_path = Path(provenance["cache_path"])
            register(cache_path)
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            for window in payload["windows"]:
                archive = window.get("native_masks")
                if archive is not None:
                    register(cache_path.parent / archive["path"])
            register_dataset(tile_dir / "image.tif")
            register_dataset(tile_dir / "dsm.tif")
            if provenance.get("whitelist", {}).get("applied"):
                raise ValueError("Registry must be constructed from unfiltered common mapped products")
            if provenance.get("candidate_protocol_id") != "sam3-native-w512-stride384-v1":
                raise ValueError("Unexpected native cache window protocol")
            current_model = {key: provenance["model"].get(key) for key in MODEL_KEYS}
            current_model["inference"] = provenance["inference"]
            if model_lock is not None and model_lock != current_model:
                raise ValueError("Tile caches do not share model and inference contract")
            model_lock = current_model
            tile_frames[tile.tile_id], provenances[tile.tile_id] = frame, provenance
        coverage_frame = gpd.GeoDataFrame(pd.concat(coverages, ignore_index=True), geometry="geometry", crs=crs)
        roi = coverage_frame.geometry.union_all()
        difference = roi.symmetric_difference(selected_splits.geometry.union_all()).area
        if not incomplete and difference > 1e-5:
            raise ValueError(f"{region}: phase split and exact tile ownership coverage disagree: {difference} m2")
        common, decisions = shared_native_selection(tile_frames, contexts, catalog, region_roi, list(tile_group.tile_id))
        for tile in tile_group.tile_id:
            whitelist["tiles"][tile] = sorted(common.loc[common.source_tile.eq(tile), "building_id"].astype(str))
        prior_path = dataset / "regions" / region / "osm_master.gpkg"
        register_dataset(prior_path)
        prior = gpd.read_file(prior_path).to_crs(crs)
        prior["source"] = "OSM"
        if "owner_tile_id" not in prior:
            prior["owner_tile_id"] = prior.geometry.map(lambda g: owner_for_geometry(g, catalog, region_roi))
        prior = prior.loc[prior.owner_tile_id.astype(str).isin(set(tile_group.tile_id))].copy()
        prior = prior.sort_values("building_id", kind="stable").reset_index(drop=True)
        validate_buildings(prior)
        destination = output / "regional" / region
        destination.mkdir(parents=True, exist_ok=True)
        write_vectors(common, destination / "common_native.gpkg")
        write_vectors(prior, destination / "original_selected_prior.gpkg")
        write_vectors(coverage_frame, destination / "evaluation_roi.gpkg")
        decisions.to_csv(destination / "common_owner_duplicate_decisions.csv", index=False)
        region_inputs[region] = {"common": common, "prior": prior, "roi_frame": coverage_frame, "roi": roi,
                                 "tile_group": tile_group, "contexts": contexts, "provenances": provenances,
                                 "split_roi_difference_m2": difference}
    registry = {"schema_version": REGISTRY_SCHEMA, "phase": args.phase, "incomplete_engineering_subset": incomplete,
                "model": model_lock, "selection_protocol": protocol,
                "regions": {region: {"candidate_count": len(v["common"]), "original_osm_count": len(v["prior"]),
                                     "evaluation_roi_tile_count": len(v["tile_group"]), "split_roi_difference_m2": v["split_roi_difference_m2"]}
                            for region, v in region_inputs.items()}}
    whitelist_path = output / "native_candidate_whitelist.json"
    if whitelist_path.exists():
        old = json.loads(whitelist_path.read_text(encoding="utf-8"))
        if old != json_finite(whitelist):
            raise ValueError("Existing locked whitelist differs; use a new output version")
    write_json(whitelist_path, whitelist)
    registry["native_candidate_whitelist"] = str(whitelist_path)
    write_json(output / "common_registry.json", registry)
    audit["whitelist_path"] = str(whitelist_path)
    audit["truth_read_during_common_selection"] = False
    if args.lock_only:
        audit.update(status="common_registry_complete", inputs=inputs,
                     finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(output / "registry_metadata.json", audit)
        print(json.dumps({"status": audit["status"], "whitelist": str(whitelist_path),
                          "regions": registry["regions"]}), flush=True)
        return
    if args.full_root is None:
        raise ValueError("--full-root required after common whitelist is locked")
    full_root = args.full_root.resolve()
    fusion_path = ROOT / "Paper/scripts/evaluate_fusion_controls_20261007.py"
    register(fusion_path)
    fusion = import_local("native_regional_canonical_fusion", fusion_path)
    register(ROOT / "Paper/scripts/evaluate_boundary_20261006.py")
    register(ROOT / "Paper/scripts/evaluate_thesis_boundary_20261006.py")
    # Only the immutable regularize functions are imported. No global roots are
    # patched and no old CLI/batch script executes.
    spur_path, branch_path = release / "source/dl_spur_regularization.py", release / "source/dl_branch_regularization.py"
    register(spur_path); register(branch_path)
    spur = import_local("native_frozen_spur", spur_path)
    branch = import_local("native_frozen_branch", branch_path)
    metrics, completion_rows, correction_rows, sources, transitions, reason_rows = [], [], [], [], [], []
    audit["full_tile_candidate_counts"] = []
    for region, context in region_inputs.items():
        common, prior, roi_frame, roi = context["common"], context["prior"], context["roi_frame"], context["roi"]
        prior_ids, common_ids = set(prior.building_id.astype(str)), set(common.building_id.astype(str))
        destination = output / "regional" / region
        tile_frames, diagnostics, layers = {}, {}, {layer: {} for layer in args.stage_layers}
        for tile in context["tile_group"].tile_id:
            directory = full_root / tile / "gamof_sam3_tile"
            frame_path, provenance_path = directory / "buildings.gpkg", directory / "native_candidate_provenance.json"
            config_path = full_root / tile / "configuration.json"
            for path in [frame_path, provenance_path, config_path, full_root / tile / "status.json"]:
                register(path)
            state = json.loads((full_root / tile / "status.json").read_text(encoding="utf-8"))
            if state.get("state") != "tile_development_complete":
                raise ValueError(f"{tile}: full tile route incomplete")
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if args.full_route == "osm_geometry_only_preserve_sam3":
                if not (config["alignment"].get("enabled") is True
                        and config["alignment"].get("geometry_update_existing_only") is True
                        and config["dl"]["quality_filter"].get("enabled") is True
                        and config["dl"]["quality_filter"].get("screening_enabled") is True
                        and config["dl"]["quality_filter"].get("smoothing_enabled") is False
                        and config["acm"].get("enabled") is True
                        and config["acm"].get("deformation_enabled") is True
                        and config["acm"].get("deformation_existing_only") is True):
                    raise ValueError(f"{tile}: config does not declare the OSM-only geometry preservation route")
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            if not provenance.get("whitelist", {}).get("applied"):
                raise ValueError(f"{tile}: full adapter did not apply shared upstream candidate membership")
            raw = gpd.read_file(common_root / tile / "common/sam3_standalone.gpkg")
            retained = raw.loc[raw.building_id.astype(str).isin(whitelist["tiles"][tile])]
            if provenance.get("common_candidate_count") != len(retained):
                raise ValueError(f"{tile}: full route and shared membership candidate counts differ")
            audit["full_tile_candidate_counts"].append({"tile_id": tile, "selected_common_count": len(retained)})
            frame = gpd.read_file(frame_path).to_crs(prior.crs)
            tile_frames[tile] = frame
            diag_path = directory / "diagnostics.csv.gz"
            if not diag_path.exists():
                diag_path = directory / "diagnostics.csv"
            diagnostics[tile] = pd.read_csv(diag_path) if diag_path.exists() else pd.DataFrame()
            if diag_path.exists():
                register(diag_path)
            for item in diagnostics[tile].to_dict("records"):
                uid = item.get("candidate_uid")
                if pd.isna(uid):
                    uid = item.get("building_id")
                if pd.isna(uid):
                    continue
                uid = str(uid)
                source = "DL" if uid.startswith("SAM3_") else "OSM" if uid in prior_ids else "outside_phase_or_unknown"
                record = {"region": region, "source_tile": tile, "building_id": uid, "source": source,
                          "in_shared_native_registry": uid in common_ids}
                for key in ["stage", "reason", "native_instance_id", "native_score", "native_window_id",
                            "dsm_valid_fraction", "dsm_inside_raster_area_fraction", "dsm_sample_count",
                            "roof_variance_m2", "shape_distance", "smoothed", "registration_status",
                            "consensus_status", "refinement_status"]:
                    if key in item:
                        record[key] = item[key]
                reason_rows.append(record)
            if args.stage_layers:
                stage_path = directory / "stages.gpkg"
                register(stage_path)
                for layer in args.stage_layers:
                    layers[layer][tile] = gpd.read_file(stage_path, layer=layer).to_crs(prior.crs)
        simple, simple_decisions = regional_simple_fusion(prior, common, fusion.overlap_fraction)
        simple_decisions.to_csv(destination / "regional_simple_fusion_decisions.csv", index=False)
        precleanup, owner_decisions = assemble_full_frame(tile_frames, common, prior, context["contexts"], diagnostics)
        owner_decisions.to_csv(destination / "full_osm_owner_decisions.csv", index=False)
        if args.full_route == "gamof_sam3":
            spur_only, spur_audit = spur.regularize(precleanup)
            branch_only, branch_alone_audit = branch.regularize(precleanup)
            final, branch_audit = branch.regularize(spur_only)
            for name, rows in [("spur", spur_audit), ("branch_after_spur", branch_audit), ("branch_without_spur", branch_alone_audit)]:
                pd.DataFrame(rows).to_csv(destination / f"{name}_regularization_audit.csv", index=False)
            cleanup_policy = {"route": args.full_route, "spur": "frozen read-only function", "branch": "frozen read-only function",
                              "no_branch": "spur only", "no_spur": "branch directly on precleanup"}
        else:
            preservation = assert_preserved_native_geometry(precleanup, common)
            final = precleanup.copy()
            assert_preserved_native_geometry(final, common)
            cleanup_policy = {"route": args.full_route, "spur": "skipped to preserve surviving raw SAM3 WKB",
                              "branch": "skipped to preserve surviving raw SAM3 WKB", **preservation}
        write_json(destination / "regional_regularization_policy.json", cleanup_policy)
        routes = {"M0": prior, "sam3_native": common, "osm_plus_sam3_native": simple}
        stage_names = []
        for layer, frames in layers.items():
            name = f"{args.full_route}_stage_{layer}"
            stage_frame, decisions = assemble_full_frame(frames, common, prior, context["contexts"], diagnostics)
            if args.full_route == "osm_geometry_only_preserve_sam3":
                assert_preserved_native_geometry(stage_frame, common)
            decisions.to_csv(destination / f"{name}_owner_decisions.csv", index=False)
            routes[name] = stage_frame
            stage_names.append(name)
        if args.full_route == "gamof_sam3":
            routes.update(gamof_sam3_precleanup=precleanup, gamof_sam3_no_branch=spur_only,
                          gamof_sam3_no_spur=branch_only, gamof_sam3_full=final)
            chain = ["osm_plus_sam3_native", *stage_names, "gamof_sam3_precleanup", "gamof_sam3_no_branch", "gamof_sam3_full"]
        else:
            routes[args.full_route] = final
            chain = ["osm_plus_sam3_native", *stage_names, args.full_route]
        for previous, method in zip(chain[:-1], chain[1:]):
            transitions.extend(identity_transition(routes[previous], routes[method], region=region, previous=previous, method=method))
        truth_path = args.truth_root.resolve() / region / "truth.gpkg"
        register(truth_path)
        primary_truth = prepare(gpd.read_file(truth_path, layer="T_auto"), str(prior.crs), "building_id")
        baseline_record, baseline_instances, _, _, _ = fusion.score(prepare(prior, str(prior.crs), "building_id"), primary_truth,
                                                                  roi_frame, region=region, method="M0", fresh_area=fresh_area(prior, primary_truth, roi_frame))
        cohorts, initial_pairs = fixed_cohorts(prior, primary_truth, roi, baseline_instances, fusion.formal, fusion.overlap_fraction)
        if args.phase == "test":
            actual = {"T_auto": len(cohorts), "fixed_missing": int(cohorts.cohort.eq("M").sum()), "initial_osm_tp": len(initial_pairs)}
            if actual != population["expected_by_region"][region]:
                raise ValueError(f"Selected-owner reference population differs from protocol: {region} {actual}")
        cohorts.to_csv(destination / "fixed_cohorts.csv", index=False)
        initial_pairs.to_csv(destination / "fixed_initial_osm_pairs.csv", index=False)
        audit.setdefault("fixed_development_or_test_denominators", {})[region] = {
            "truth_layer": "T_auto", "fixed_missing_n": int(cohorts.cohort.eq("M").sum()),
            "fixed_initial_osm_tp_n": len(initial_pairs), "fixed_reference_population_n": len(cohorts),
            "derivation": "recomputed using this phase ROI and original selected phase-owner OSM; never borrowed from another split"}
        truth_samples = fusion.boundary.samples(fusion.formal(primary_truth, roi)) if args.with_boundaries or args.phase == "test" else None
        for method, frame in routes.items():
            write_vectors(frame, destination / f"{method}.gpkg")
            for truth_name in args.truth_layers:
                truth = primary_truth if truth_name == "T_auto" else prepare(gpd.read_file(truth_path, layer=truth_name), str(prior.crs), "building_id")
                prepared = prepare(frame, str(prior.crs), "building_id")
                boundaries = truth_name == "T_auto" and method in MAIN_METHODS and (args.with_boundaries or args.phase == "test")
                record, instances, sensitivities, _, formal_frame = fusion.score(prepared, truth, roi_frame, region=region, method=method,
                                                                                  fresh_area=fresh_area(frame, truth, roi_frame),
                                                                                  with_boundaries=boundaries, truth_samples=truth_samples if boundaries else None,
                                                                                  compute_geometry=False)
                record.update(truth=truth_name, phase=args.phase, input_tiles=len(context["tile_group"]),
                              incomplete_engineering_subset=incomplete, source_cache="native masks with shared raw region membership",
                              area_operation_order="clip each polygon to ROI then union (Code.metrics.area_metrics); no geometry snapping")
                if method == args.full_route:
                    record["regional_regularization_policy"] = "skip spur and branch; surviving native raw WKB verified"
                instances.to_csv(destination / f"{method}_{truth_name}_instances.csv", index=False)
                write_json(destination / f"{method}_{truth_name}_metrics.json", record)
                if sensitivities:
                    pd.DataFrame(sensitivities).to_csv(destination / f"{method}_boundary_tolerances.csv", index=False)
                metrics.append(record)
                if truth_name == "T_auto":
                    completion, corrections, matches = cohort_scores(frame, formal_frame, instances, cohorts, initial_pairs, primary_truth,
                                                                     region=region, method=method)
                    completion_rows.append(completion)
                    correction_rows.extend(corrections.to_dict("records"))
                    matches.to_csv(destination / f"{method}_new_object_matches.csv", index=False)
                    sources.extend(source_summary(frame, formal_frame, instances, region=region, method=method))
                print(f"{args.phase} {region} {method} {truth_name}: area/object F1 {record['area_f1']:.6f}/{record['object_f1']:.6f}", flush=True)
                pd.DataFrame(metrics).to_csv(output / "regional_metrics.csv", index=False)
        print(f"{region} fixed missing={int(cohorts.cohort.eq('M').sum())}; initial OSM TP={len(initial_pairs)}", flush=True)
    pd.DataFrame(completion_rows).to_csv(output / "completion_metrics.csv", index=False)
    pd.DataFrame(correction_rows).to_csv(output / "fixed_correction_pairs.csv", index=False)
    pd.DataFrame(sources).to_csv(output / "source_stage_summary.csv", index=False)
    pd.DataFrame(transitions).to_csv(output / "identity_stage_transitions.csv", index=False)
    reason_frame = pd.DataFrame(reason_rows)
    reason_frame.to_csv(output / "source_stage_reasons.csv", index=False)
    if len(reason_frame) and {"stage", "reason"} <= set(reason_frame):
        reason_frame.groupby(["region", "source", "stage", "reason", "in_shared_native_registry"], dropna=False).size().rename("events_n").reset_index().to_csv(output / "source_stage_reason_summary.csv", index=False)
    metric_frame = pd.DataFrame(metrics)
    metric_fields = ["global_iou", "area_precision", "area_recall", "area_f1", "object_precision", "object_recall", "object_f1"]
    if "boundary_f1" in metric_frame:
        metric_fields += ["boundary_precision", "boundary_recall", "boundary_f1"]
    metric_frame.loc[metric_frame.truth.eq("T_auto")].groupby("method", sort=False)[metric_fields].mean().reset_index().to_csv(output / "equal_region_macro_metrics.csv", index=False)
    audit.update(status="pass", inputs=inputs,
                 finished_utc=datetime.now(timezone.utc).isoformat(),
                 old_outputs_written=False, truth_used_for_selection=False, parameters_tuned=False,
                 prior_contract="unchanged original OSM owned by the selected phase tiles; simple fusion evaluated after common regional stitching",
                 full_context_limit="full tile quality gate sees normal immutable processing-context OSM, which may include outside-phase context records near the boundary")
    write_json(output / "evaluation_metadata.json", audit)
    print("PASS: shared native region routes assembled and evaluated", flush=True)


if __name__ == "__main__":
    main()
