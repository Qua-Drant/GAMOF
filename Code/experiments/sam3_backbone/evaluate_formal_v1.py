"""Fresh, resumable formal evaluation of saved, owner-selected predictions.

This entry performs no inference, geometry optimization or configuration
selection.  Grouping is an explicitly supplementary evaluation view.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from Code.evaluation import match_pairs, prediction_grouping_view, prepare
from Code.experiment import require_output_path
from Code.geometry import exact_unique, increased_overlap_pairs, write_native_gpkg
from Code.experiments.sam3_backbone import evaluate_development_v2 as canonical
from Code.experiments.sam3_backbone.assemble_native_regions import fixed_cohorts

REGION_N = {"Brooklyn": 120, "DanDong": 22, "GuangZhou": 11}
TRUTHS = ("T_auto", "T_existing", "T_part")
VIEWS = ("single_instance", "geometry_grouped_v1")
ROLES = {"main", "ablation", "descriptive_boundary", "descriptive_unselected",
         "baseline", "prior_guided_late"}
AREA_FIELDS = ("global_iou", "area_precision", "area_recall", "area_f1", "tp_area", "fp_area", "fn_area")
# Absolute workspace roots under which saved formal records were written; supplied
# at run time (";"-separated) instead of hard-coding private machine paths.
RECORDED_WORKSPACE_ROOTS = tuple(
    PureWindowsPath(item) if PureWindowsPath(item).drive else PurePosixPath(item)
    for item in (part.strip() for part in os.environ.get("GAMOF_RECORDED_WORKSPACE_ROOTS", "").split(";"))
    if item)
_WORKER_STATE = None


def project_path(value, *, require_file=True):
    """Map only declared workspace prefixes, preserving the entire relative path."""
    text = str(value).replace("\\", "/")
    windows = PureWindowsPath(text)
    path = windows if windows.drive else PurePosixPath(text)
    if not path.parts or ".." in path.parts or (windows.drive and not path.is_absolute()):
        raise ValueError(f"Invalid formal project path: {value}")
    if path.is_absolute():
        local_root = type(path)(ROOT.as_posix())
        for root in (local_root, *RECORDED_WORKSPACE_ROOTS):
            if type(path) is type(root) and path.is_relative_to(root):
                path = path.relative_to(root)
                break
        else:
            raise ValueError(f"Unrecognized formal workspace root: {value}")
    if any(":" in part for part in path.parts):
        raise ValueError(f"Invalid formal project path: {value}")
    resolved = ROOT.joinpath(*path.parts).resolve()
    if require_file and not resolved.is_file():
        raise FileNotFoundError(f"Formal source does not exist: {value} -> {resolved}")
    return resolved


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canonical.write_json(path, value)


def flag(value, default=False):
    if value is None or str(value).strip() == "":
        return default
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if str(value).lower() in {"true", "1"}:
        return True
    if str(value).lower() in {"false", "0"}:
        return False
    raise ValueError(f"Explicit boolean registry value required: {value}")


def protocol_context(protocol_path, *, verify_population=True):
    protocol = read_json(protocol_path)
    if (protocol.get("protocol_id") != "gamof-sam3-formal-v1"
            or protocol.get("phase") != "formal"
            or protocol.get("allow_formal_execution") is not True):
        raise ValueError("Explicit authorization for the fixed formal-v1 protocol is required")
    lock = protocol.get("configuration_lock", {})
    if protocol.get("lock_path"):
        lock = read_json(project_path(protocol["lock_path"])).get("configuration_lock", {})
    if lock.get("status") != "locked" or lock.get("method") != "guarded_overlap":
        raise ValueError("The unchanged development-selected guarded_overlap must be locked")
    record_path = lock.get("record")
    if record_path:
        record = read_json(project_path(record_path))
        identity = {key: record.get(key) for key in ("status", "locked_configuration", "protocol_fingerprint",
            "source_configuration_fingerprint", "lockset_fingerprint")}
        if (identity["status"] != "locked" or identity["locked_configuration"] != "guarded_overlap"
                or any(not isinstance(identity[key], str) or not re.fullmatch(r"[a-f0-9]{64}", identity[key])
                       for key in ("protocol_fingerprint", "source_configuration_fingerprint", "lockset_fingerprint"))):
            raise ValueError("Actual runtime configuration lock identity is unavailable")
        # These are existing, explicitly authorized configuration fingerprints.
        # This evaluator computes no file/data/checkpoint hashes.
        protocol = protocol | {"evaluation_configuration_lock_identity": identity}
    evaluation = protocol.get("evaluation", {})
    required = {"primary_truth": "T_auto", "truth_layers": list(TRUTHS), "prediction_views": list(VIEWS),
                "matching_iou": .5, "boundary_spacing_m": .25, "boundary_primary_tolerance_m": 1.,
                "reference_regrouping": False, "configuration_selection_performed": False}
    if protocol.get("automatic_configuration_selection") is not False or any(evaluation.get(key) != value for key, value in required.items()):
        raise ValueError("The frozen primary, reference, grouping and no-selection evaluation contract changed")
    regions = protocol.get("region_inputs", {})
    if set(regions) != set(REGION_N):
        raise ValueError("Exactly the three fixed formal regions are required")
    if verify_population:
        metadata = pd.read_csv(ROOT / "Dataset/metadata.csv", dtype=str)
        formal = metadata.loc[metadata.split.ne("brooklyn_dev")]
        for region, expected_n in REGION_N.items():
            expected = set(formal.loc[formal.region.eq(region), "tile_id"])
            supplied = regions[region].get("tiles", [])
            if len(expected) != expected_n or len(supplied) != expected_n or set(supplied) != expected:
                raise ValueError(f"Unchanged selected-owner formal tile identities required: {region}")
    for record in regions.values():
        if tuple(record.get("truth_layers", TRUTHS)) != TRUTHS:
            raise ValueError("Reference layers and their distinct labels must remain unchanged")
    grouping_path = project_path(protocol.get("evaluation", {}).get("prediction_grouping_protocol",
        "configs/sam3_backbone/prediction_grouping_evaluation_v1.json"))
    grouping = read_json(grouping_path)
    from Code.evaluation import PREDICTION_GROUPING_RULE
    if (grouping.get("protocol_id") != "gamof-prediction-grouping-evaluation-v1"
            or grouping.get("rule") != PREDICTION_GROUPING_RULE
            or grouping.get("reference_used_for_rule_design_or_grouping") is not False):
        raise ValueError("The preregistered source-neutral geometry grouping must remain unchanged")
    registry_path = project_path(protocol["case_registry_csv"])
    registry = pd.read_csv(registry_path, dtype=str).fillna("")
    required = {"region", "method", "role", "vector_path"}
    if not required <= set(registry) or registry.duplicated(["region", "method"]).any():
        raise ValueError("Unique, explicit regional method source records are required")
    for row in registry.to_dict("records"):
        if (row["region"] not in REGION_N or row["role"] not in ROLES
                or not re.fullmatch(r"[A-Za-z0-9_]+", row["method"])):
            raise ValueError("Invalid declared formal case")
        declared_role = protocol.get("method_roles", {}).get(row["method"])
        if declared_role is not None and row["role"] != declared_role:
            raise ValueError("The declared main/ablation/descriptive role changed")
    output = project_path(protocol["output_root"], require_file=False)
    if not output.is_relative_to((ROOT / "results").resolve()):
        raise ValueError("Formal science outputs must be inside their independent results root")
    return protocol, grouping, registry, output


def matches_locked(prediction, truth):
    """Existing IoU>=.5 matcher on already locked populations; no ROI step."""
    pairs = match_pairs(prediction, truth, .5)
    matched_p, matched_t = {i for i, _, _ in pairs}, {j for _, j, _ in pairs}
    rows = [{"prediction_id": prediction.iloc[i]._id, "gt_id": truth.iloc[j]._id,
             "object_status": "TP", "match_iou": iou,
             "prediction_source": prediction.iloc[i].get("source")} for i, j, iou in pairs]
    rows += [{"prediction_id": prediction.iloc[i]._id, "gt_id": None,
              "object_status": "FP", "match_iou": None,
              "prediction_source": prediction.iloc[i].get("source")}
             for i in range(len(prediction)) if i not in matched_p]
    rows += [{"prediction_id": None, "gt_id": truth.iloc[j]._id,
              "object_status": "FN", "match_iou": None, "prediction_source": None}
             for j in range(len(truth)) if j not in matched_t]
    return pd.DataFrame(rows, columns=["prediction_id", "gt_id", "object_status", "match_iou", "prediction_source"])


def score_grouped_locked(view, truth_population, single_record, *, truth_samples=None):
    """Reuse canonical matching/BF1 with group membership already fixed."""
    matches = matches_locked(view, truth_population)
    n = int(matches.object_status.eq("TP").sum())
    p, t = len(view), len(truth_population)
    record = dict(single_record)
    record.update(prediction_view="geometry_grouped_v1", n_gt=t, n_final_unique=p,
        n_matched=n, n_fp=p - n, n_fn=t - n,
        object_precision=n / p if p else 0., object_recall=n / t if t else 0.,
        object_f1=2 * n / (p + t) if p + t else 0.,
        area_origin="same method/reference original full-input fresh canonical area; not grouped population",
        roi_population_locked_before_grouping=True, second_roi_selection=False)
    boundaries = canonical.fusion.boundary.boundary_scores(view, truth_population, truth_samples)
    primary = next(row for row in boundaries if row["tolerance_m"] == 1.)
    record.update(primary)
    return record, matches, boundaries


def group_deduplication(view, membership):
    """Keep all member aliases when identical group unions are deduplicated."""
    ordered = view.sort_values("_id", kind="stable").reset_index(drop=True)
    aliases = {}
    for i, row in ordered.iterrows():
        prior = sorted(int(j) for j in ordered.sindex.query(row.geometry)
                       if int(j) < i and row.geometry.equals(ordered.geometry.iloc[int(j)]))
        aliases[row["_id"]] = aliases[ordered.iloc[prior[0]]["_id"]] if prior else row["_id"]
    selected = exact_unique(ordered).reset_index(drop=True)
    mapping = membership.copy()
    mapping["scoring_group_id"] = mapping.group_id.map(aliases)
    mapping["is_exact_group_alias"] = mapping.group_id.ne(mapping.scoring_group_id)
    if mapping.scoring_group_id.isna().any() or not set(mapping.scoring_group_id) <= set(selected._id):
        raise AssertionError("Grouping lost an original member or duplicate-group alias")
    group_aliases = pd.DataFrame([{"group_id": uid, "scoring_group_id": alias,
                                  "is_exact_group_alias": uid != alias} for uid, alias in aliases.items()])
    return selected, mapping, group_aliases


def read_vector(path, *, layer="", id_field="building_id", crs=None, owner_tiles=None):
    frame = gpd.read_file(project_path(path), **({"layer": layer} if layer else {}))
    census = {"source_population_n": len(frame), "missing_owner_excluded_n": 0,
              "outside_selected_owner_excluded_n": 0}
    if owner_tiles is not None:
        if "owner_tile_id" not in frame:
            raise ValueError("Original owner metadata is required; do not infer ownership from output geometry")
        owner = frame.owner_tile_id
        missing = owner.isna() | owner.astype(str).str.strip().isin({"", "nan", "None", "<NA>"})
        keep = ~missing & owner.astype(str).isin(set(map(str, owner_tiles)))
        census.update(missing_owner_excluded_n=int(missing.sum()),
                      outside_selected_owner_excluded_n=int((~missing & ~keep).sum()))
        frame = frame.loc[keep].copy()
    frame = prepare(frame, crs or str(frame.crs), id_field)
    frame["building_id"] = frame["_id"]
    frame.attrs["source_population_census"] = census
    return frame


def load_region(protocol, region):
    inputs = protocol["region_inputs"][region]
    roi_frame = gpd.read_file(project_path(inputs["roi_path"]))
    coverage = [gpd.read_file(ROOT / "Dataset" / row.dataset_path / "coverage.gpkg").to_crs(roi_frame.crs)
        for row in pd.read_csv(ROOT / "Dataset/metadata.csv").loc[lambda x: x.tile_id.isin(inputs["tiles"])].itertuples()]
    roi = roi_frame.geometry.union_all()
    actual = gpd.GeoDataFrame(pd.concat(coverage, ignore_index=True), crs=roi_frame.crs).geometry.union_all()
    if roi.symmetric_difference(actual).area > 1e-5:
        raise ValueError("Formal ROI differs from the unchanged selected tile coverage")
    crs = str(roi_frame.crs)
    prior, native = [read_vector(inputs[key], crs=crs) for key in ("prior_path", "native_path")]
    if "owner_tile_id" not in prior or not set(prior.owner_tile_id.astype(str)) <= set(inputs["tiles"]):
        raise ValueError("Prior population does not preserve the original selected owners")
    prior["source"] = "OSM"
    native["source"] = "DL"
    truths = {label: read_vector(inputs["truth_path"], layer=label, crs=crs) for label in TRUTHS}
    return {"inputs": inputs, "roi_frame": roi_frame, "roi": roi, "prior": prior, "native": native,
            "truths": truths, "crs": crs}


def inspect_invariants(frame, row, context):
    """Verify actual geometry/identity in addition to declared run completion."""
    if row.get("runtime_complete_path"):
        state = read_json(project_path(row["runtime_complete_path"]))
        if state.get("status", state.get("state")) not in {"pass", "complete", "success"}:
            raise ValueError("Formal prediction execution is not complete")
    if not flag(row.get("requires_invariants")):
        return {"status": "not_applicable"}
    declared = read_json(project_path(row["invariants_path"]))
    if declared.get("status") != "pass":
        raise ValueError("A new formal run has not passed its declared invariants")
    if row["role"] == "descriptive_boundary":
        previous_path = declared.get("before_main_path")
        if not previous_path:
            raise ValueError("Boundary-only descriptive output needs its unchanged main comparator")
        reference = read_vector(previous_path, crs=context["crs"])
        eligible = set(map(str, declared.get("eligible_ids", [])))
        for key in ("native_boundary_regularization", "only_native_matched_geometries_changed"):
            if declared.get(key) is not True:
                raise ValueError("Boundary-only descriptive scope was not preserved")
    else:
        reference = read_vector(context["inputs"]["append_path"], crs=context["crs"])
        eligible = set()
        for key in ("identity_preserved", "original_owner_preserved", "native_geometry_preserved",
                    "regional_collision_guard_enabled", "last_valid_fallback_enabled"):
            if declared.get(key) is not True:
                raise ValueError(f"Formal invariant is unavailable: {key}")
        if declared.get("all_stage_identity_checks_n") != 4 * len(context["inputs"]["tiles"]):
            raise ValueError("Formal stage identity checks do not cover all selected tiles")
    if declared.get("configuration_fingerprints_verified") is not True:
        raise ValueError("The authorized configuration fingerprints have not been verified")
    a, b = reference.set_index("building_id"), frame.set_index("building_id")
    if not a.index.is_unique or not b.index.is_unique or set(a.index) != set(b.index):
        raise ValueError("Formal run changed the original identity population")
    b = b.loc[a.index]
    for field in ("source", "owner_tile_id"):
        if field not in b or field not in a or not a[field].astype(str).equals(b[field].astype(str)):
            raise ValueError(f"Formal identity attribute changed: {field}")
    changed = {uid for uid in a.index if a.at[uid, "geometry"].wkb != b.at[uid, "geometry"].wkb}
    if row["role"] == "descriptive_boundary":
        if not changed <= eligible:
            raise ValueError("Boundary descriptive output changed a noneligible geometry")
    elif any(uid in changed for uid in a.index[a.source.eq("DL")]):
        raise ValueError("Formal run changed a native append geometry")
    if increased_overlap_pairs(a.geometry.to_numpy(), b.geometry.to_numpy(), .25).shape[1]:
        raise ValueError("Formal run introduced a collision against its immutable comparator")
    return {"status": "pass", "identity_n": len(a), "changed_n": len(changed),
            "actual_sources_owners_verified": True, "actual_no_new_conflicts_verified": True}


def fixed_diagnostics(frame, prior, native, truth_population, roi, raw_matches, matches):
    """Post-hoc fixed-P0 anchors only; never used to accept or select geometry."""
    initial = raw_matches.loc[raw_matches.object_status.eq("TP"), ["prediction_id", "gt_id", "match_iou"]]
    stats, pairs = canonical.registration_pair_statistics(frame, prior, truth_population, roi, initial, matches)
    fixed = {str(row.prediction_id): str(row.gt_id) for row in initial.itertuples()}
    before, after, references, candidates = (x.set_index("building_id" if x is not truth_population else "_id")
        for x in (prior, frame, truth_population, native))
    replacements = []
    for uid in sorted(set(before.index) & set(after.index)):
        row = after.loc[uid]
        candidate = row.get("native_alternative_uid")
        if pd.isna(candidate) or str(candidate) not in candidates.index:
            continue
        candidate = str(candidate)
        if row.geometry.wkb != candidates.at[candidate, "geometry"].wkb:
            continue
        anchors = []
        for j in truth_population.sindex.query(before.at[uid, "geometry"], predicate="intersects"):
            reference = truth_population.iloc[int(j)]
            value = canonical.geometry_iou(before.at[uid, "geometry"], reference.geometry)
            if value > 0:
                anchors.append((-value, str(reference["_id"])))
        target, ambiguity = fixed.get(str(uid)), len(anchors)
        anchor_kind = "original_raw_osm_tp_pair" if target is not None else "original_positive_iou_anchor"
        if target is None:
            target = sorted(anchors)[0][1] if anchors else None
            if target is None:
                anchor_kind = "no_original_positive_overlap_no_forced_pair"
        initial_iou = canonical.geometry_iou(before.at[uid, "geometry"], references.at[target, "geometry"]) if target else None
        final_iou = canonical.geometry_iou(row.geometry, references.at[target, "geometry"]) if target else None
        delta = final_iou - initial_iou if target else None
        replacements.append({"osm_id": uid, "native_candidate_uid": candidate, "gt_id": target,
            "anchor_kind": anchor_kind, "original_positive_anchor_n": ambiguity,
            "original_multiple_positive_anchors": ambiguity > 1,
            "original_iou": initial_iou, "final_iou": final_iou, "iou_delta": delta,
            "iou_improved": delta > 1e-12 if delta is not None else None,
            "iou_decreased": delta < -1e-12 if delta is not None else None,
            "retained_original_identity": True, "native_wkb_verified": True,
            "original_representative_in_roi": bool(roi.covers(before.at[uid, "geometry"].representative_point())),
            "current_representative_in_roi": bool(roi.covers(row.geometry.representative_point()))})
    pair_frame = pd.DataFrame(pairs, columns=["osm_id", "gt_id", "original_iou", "final_identity_iou", "iou_delta",
        "retained_identity", "self_detected_at_05", "reference_detected_any_source", "current_representative_in_roi",
        "material_gain_005", "material_loss_005"])
    if len(pair_frame):
        pair_frame["true_deletion"] = ~pair_frame.retained_identity
        pair_frame["roi_exit"] = pair_frame.retained_identity & ~pair_frame.current_representative_in_roi
        pair_frame["lost_self_iou_detection"] = ~pair_frame.self_detected_at_05
        pair_frame["lost_any_source_detection"] = ~pair_frame.reference_detected_any_source
        actual_tp = set(zip(matches.loc[matches.object_status.eq("TP"), "prediction_id"],
                            matches.loc[matches.object_status.eq("TP"), "gt_id"]))
        pair_frame["self_standard_match_to_original_reference"] = [
            (row.osm_id, row.gt_id) in actual_tp for row in pair_frame.itertuples()]
        pair_frame["self_standard_match_lost"] = ~pair_frame.self_standard_match_to_original_reference
        stats["fixed_self_standard_match_n"] = int(pair_frame.self_standard_match_to_original_reference.sum())
        stats["fixed_self_standard_match_lost_n"] = int(pair_frame.self_standard_match_lost.sum())
    replacement_columns = ["osm_id", "native_candidate_uid", "gt_id", "anchor_kind", "original_positive_anchor_n",
        "original_multiple_positive_anchors", "original_iou", "final_iou", "iou_delta", "iou_improved", "iou_decreased",
        "retained_original_identity", "native_wkb_verified", "original_representative_in_roi", "current_representative_in_roi"]
    return stats, pair_frame, pd.DataFrame(replacements, columns=replacement_columns)


def case_signature(protocol, grouping, row):
    return {"protocol": protocol, "prediction_grouping_protocol": grouping,
            "case_source": row, "no_data_hashes": True}


def complete_case(folder, signature):
    marker = folder / "complete.json"
    if not marker.exists():
        return False
    record = read_json(marker)
    if record.get("status") != "complete" or record.get("context") != signature:
        raise ValueError("Completed case has different configuration/source provenance; do not overwrite")
    for label in TRUTHS:
        for view in VIEWS:
            if not (folder / label / view / "metrics.json").is_file():
                raise ValueError("Completed case is missing scientific outputs")
    return True


def evaluate_case(protocol, grouping, row, output, *, context=None):
    region, method = row["region"], row["method"]
    folder = output / "evaluation" / region / method
    signature = case_signature(protocol, grouping, row)
    if complete_case(folder, signature):
        print(f"formal {region}/{method}: completed case retained", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "context.json").exists() and read_json(folder / "context.json") != signature:
        raise ValueError("Partial case context changed; use a separate version")
    write_json(folder / "context.json", signature)
    context = context or load_region(protocol, region)
    owner_filter = row.get("owner_filter", "")
    if owner_filter not in {"", "selected_original_owner", "none"}:
        raise ValueError("Unknown owner population rule")
    frame = read_vector(row["vector_path"], layer=row.get("vector_layer", ""),
                        id_field=row.get("prediction_id_field") or "building_id", crs=context["crs"],
                        owner_tiles=context["inputs"]["tiles"] if owner_filter == "selected_original_owner" else None)
    source_census = frame.attrs["source_population_census"]
    write_json(folder / "source_population.json", source_census | {"owner_filter": owner_filter})
    invariant = inspect_invariants(frame, row, context)
    write_json(folder / "invariants_verified.json", invariant)
    grouped, membership, edges, census = prediction_grouping_view(frame, context["roi"])
    groups, membership, group_aliases = group_deduplication(grouped, membership)
    original_population = canonical.fusion.formal(frame, context["roi"])
    discrepancy = grouped.geometry.union_all().symmetric_difference(original_population.geometry.union_all()).area
    if discrepancy > 1e-6 or len(membership) != census["roi_eligible_n"]:
        raise AssertionError("Evaluation grouping changed coverage or lost an original eligible ID")
    grouping_folder = folder / "grouping"
    grouping_folder.mkdir(exist_ok=True)
    write_native_gpkg(grouped, grouping_folder / "groups.gpkg")
    membership.to_csv(grouping_folder / "members.csv", index=False)
    group_aliases.to_csv(grouping_folder / "group_aliases.csv", index=False)
    edges.to_csv(grouping_folder / "edges.csv", index=False)
    write_json(grouping_folder / "census.json", census | {"scoring_group_n": len(groups), "union_difference_m2": discrepancy})
    for label in TRUTHS:
        truth = context["truths"][label]
        population = canonical.fusion.formal(truth, context["roi"])
        samples = canonical.fusion.boundary.samples(population)
        base, matches, boundaries = canonical.evaluate_frame(frame, truth, context["roi_frame"],
            region=region, method=method, truth_samples=samples)
        common = {"phase": "formal", "truth": label, "input_tiles": len(context["inputs"]["tiles"]), **source_census,
                  "role": row["role"], "protocol_id": protocol["protocol_id"],
                  "configuration_selection": False, "prediction_path": row["vector_path"],
                  "selected_by_development_rule": row["role"] == "main",
                  "descriptive_unselected": row["role"] == "descriptive_unselected",
                  "configuration_lockset_fingerprint": protocol.get("evaluation_configuration_lock_identity", {}).get("lockset_fingerprint"),
                  "evaluation_origin": "fresh saved-prediction evaluation; no archived metrics reused",
                  "invariant_status": invariant["status"]}
        base.update(common, prediction_view="single_instance")
        single_folder = folder / label / "single_instance"
        single_folder.mkdir(parents=True, exist_ok=True)
        write_json(single_folder / "metrics.json", base)
        matches.to_csv(single_folder / "matches.csv", index=False)
        pd.DataFrame([item | common | {"prediction_view": "single_instance"} for item in boundaries]).to_csv(single_folder / "boundary.csv", index=False)
        raw_population = canonical.fusion.formal(context["prior"], context["roi"])
        raw_matches = matches_locked(raw_population, population)
        cohorts, _ = fixed_cohorts(context["prior"], truth, context["roi"], raw_matches,
                                   canonical.fusion.formal, canonical.fusion.overlap_fraction)
        cohorts.to_csv(single_folder / "fixed_reference_cohorts.csv", index=False)
        missing = set(cohorts.loc[cohorts.cohort.eq("M"), "gt_id"])
        detected = set(matches.loc[matches.object_status.eq("TP"), "gt_id"])
        write_json(single_folder / "fixed_missing.json", {"fixed_missing_n": len(missing),
            "any_source_detected_n": len(missing & detected),
            "any_source_missing_recall": len(missing & detected) / len(missing) if missing else None,
            "definition": "Original full P0 union coverage strictly below .1; reference and prior never changed"})
        if flag(row.get("fixed_prior_identity_diagnostics")):
            stats, pairs, replacements = fixed_diagnostics(frame, context["prior"], context["native"],
                population, context["roi"], raw_matches, matches)
            write_json(single_folder / "fixed_prior_summary.json", stats)
            pairs.to_csv(single_folder / "fixed_prior_pairs.csv", index=False)
            replacements.to_csv(single_folder / "actual_native_replacements.csv", index=False)
        record, group_matches, group_boundaries = score_grouped_locked(groups, population, base, truth_samples=samples)
        if any(record[key] != base[key] for key in AREA_FIELDS):
            raise AssertionError("Supplementary grouping changed the canonical area metric")
        target = folder / label / "geometry_grouped_v1"
        target.mkdir(parents=True, exist_ok=True)
        write_json(target / "metrics.json", record)
        group_matches.to_csv(target / "matches.csv", index=False)
        pd.DataFrame([record | item for item in group_boundaries]).to_csv(target / "boundary.csv", index=False)
        print(f"formal {region}/{method}/{label}: single and grouped evaluations complete", flush=True)
    write_json(folder / "complete.json", {"status": "complete", "context": signature,
        "truths": list(TRUTHS), "views": list(VIEWS), "completed_utc": datetime.now(timezone.utc).isoformat(),
        "fresh_evaluation": True, "configuration_selection": False})


def summarize(protocol, grouping, registry, output):
    """Collect completed science cases only; never call inference or evaluation."""
    records, pending, fixed = [], [], []
    for row in registry.to_dict("records"):
        folder = output / "evaluation" / row["region"] / row["method"]
        if not complete_case(folder, case_signature(protocol, grouping, row)):
            pending.append({key: row[key] for key in ("region", "method", "role", "vector_path")})
            continue
        for label in TRUTHS:
            for view in VIEWS:
                records.append(read_json(folder / label / view / "metrics.json"))
            path = folder / label / "single_instance/fixed_prior_summary.json"
            if path.is_file():
                fixed.append(read_json(path) | {"region": row["region"], "method": row["method"], "truth": label, "role": row["role"]})
    target = output / "summary"
    target.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    if len(frame):
        frame = frame.sort_values(["region", "role", "method", "truth", "prediction_view"])
        frame.to_csv(target / "all_metrics.csv", index=False)
        frame.loc[frame.truth.eq("T_auto") & frame.prediction_view.eq("single_instance")].to_csv(target / "primary_single_instance.csv", index=False)
        frame.loc[frame.prediction_view.eq("geometry_grouped_v1")].to_csv(target / "grouped_supplement.csv", index=False)
        frame.loc[frame.truth.ne("T_auto") & frame.prediction_view.eq("single_instance")].to_csv(target / "reference_level_supplement.csv", index=False)
        fields = [key for key in (*AREA_FIELDS, "object_precision", "object_recall", "object_f1", "boundary_precision", "boundary_recall", "boundary_f1") if key in frame]
        macro = frame.groupby(["method", "role", "truth", "prediction_view"], sort=True)[fields].mean().reset_index()
        count = frame.groupby(["method", "role", "truth", "prediction_view"]).region.nunique().rename("regions_completed_n").reset_index()
        macro = macro.merge(count, on=["method", "role", "truth", "prediction_view"])
        macro["all_three_regions_complete"] = macro.regions_completed_n.eq(3)
        macro.to_csv(target / "macro_metrics.csv", index=False)
    pd.DataFrame(fixed).to_csv(target / "fixed_prior_summary.csv", index=False)
    pd.DataFrame(pending).to_csv(target / "pending_cases.csv", index=False)
    state = {"status": "complete" if not pending else "partial", "protocol_id": protocol["protocol_id"],
        "expected_cases_n": len(registry), "completed_cases_n": len(registry) - len(pending),
        "pending_cases_n": len(pending), "metric_rows_n": len(frame), "configuration_selection": False,
        "primary_view": "single_instance/T_auto", "summary_runs_pipeline": False,
        "created_utc": datetime.now(timezone.utc).isoformat()}
    write_json(target / "summary.json", state)
    return frame, state


def nonprior_barrier(protocol, grouping, registry, output):
    """A completion-only gate for the separately delayed He/Vargas queue."""
    records = registry.loc[registry.role.ne("prior_guided_late")].to_dict("records")
    declared_methods = set(protocol.get("methods", [])) | set(protocol.get("baseline_methods", []))
    if declared_methods:
        declared_methods |= {"raw_osm", "append", "sam3_native", "osm_plus_rsbuilding"}
    expected = ({(region, method) for region in REGION_N for method in declared_methods}
                if declared_methods else {(row["region"], row["method"]) for row in records})
    registered = {(row["region"], row["method"]) for row in records}
    missing = sorted(expected - registered)
    completed = sum(complete_case(output / "evaluation" / row["region"] / row["method"],
        case_signature(protocol, grouping, row)) for row in records)
    barrier = {"status": "pass" if records and not missing and completed == len(records) else "pending",
        "protocol_id": protocol["protocol_id"], "expected_cases_n": len(expected | registered),
        "completed_cases_n": completed, "case_registry_rows": records,
        "missing_declared_cases": [{"region": region, "method": method} for region, method in missing],
        "truths": list(TRUTHS), "views": list(VIEWS), "completion_only_no_score_gate": True,
        "created_utc": datetime.now(timezone.utc).isoformat()}
    write_json(output / "evaluation/nonprior_complete.json", barrier)
    return barrier


def initialize_worker(protocol, grouping, output):
    global _WORKER_STATE
    _WORKER_STATE = (protocol, grouping, Path(output), {})


def evaluate_worker(row):
    protocol, grouping, output, contexts = _WORKER_STATE
    folder = output / "evaluation" / row["region"] / row["method"]
    if complete_case(folder, case_signature(protocol, grouping, row)):
        return {"region": row["region"], "method": row["method"], "state": "already_complete"}
    if row["region"] not in contexts:
        contexts[row["region"]] = load_region(protocol, row["region"])
    evaluate_case(protocol, grouping, row, output, context=contexts[row["region"]])
    return {"region": row["region"], "method": row["method"], "state": "complete"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/sam3_backbone/formal_v1.json")
    parser.add_argument("--case", nargs=2, metavar=("REGION", "METHOD"))
    parser.add_argument("--output-root", type=Path,
                        help="Fresh evaluation in a new results directory, keeping all protocol inputs unchanged")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--exclude-role", choices=sorted(ROLES), action="append", default=[])
    parser.add_argument("--allow-pending", action="store_true", help="Evaluate ready registered vectors and explicitly retain pending cases")
    args = parser.parse_args(argv)
    protocol, grouping, registry, output = protocol_context(args.protocol)
    if args.output_root is not None:
        if args.summary_only:
            parser.error("--output-root is for fresh evaluation, not --summary-only")
        output = require_output_path(args.output_root, inputs=[output])
        if output.parent != (ROOT / "results").resolve():
            raise ValueError("Fresh formal evaluation needs an independent directory directly under results")
    if args.summary_only:
        if args.case:
            parser.error("--summary-only cannot be combined with --case")
        _, state = summarize(protocol, grouping, registry, output)
        nonprior_barrier(protocol, grouping, registry, output)
        print(json.dumps(state), flush=True)
        return
    selected = registry.loc[~registry.role.isin(args.exclude_role)]
    if args.case:
        selected = selected.loc[selected.region.eq(args.case[0]) & selected.method.eq(args.case[1])]
        if len(selected) != 1:
            raise ValueError("Exactly one declared regional method case is required")
    ready = []
    for row in selected.to_dict("records"):
        try:
            project_path(row["vector_path"])
        except FileNotFoundError:
            if not args.allow_pending:
                raise
            print(f"formal {row['region']}/{row['method']}: prediction pending", flush=True)
            continue
        ready.append(row)
    if args.output_root is not None:
        output.mkdir(parents=True, exist_ok=False)
    if args.workers == 1:
        initialize_worker(protocol, grouping, output)
        for row in ready:
            evaluate_worker(row)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                                 initargs=(protocol, grouping, output)) as pool:
            for result in pool.map(evaluate_worker, ready, chunksize=1):
                print(json.dumps(result), flush=True)
    _, state = summarize(protocol, grouping, registry, output)
    nonprior_barrier(protocol, grouping, registry, output)
    print(json.dumps(state), flush=True)


if __name__ == "__main__":
    main()
