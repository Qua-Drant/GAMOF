"""Fresh evaluation and preregistered selection on the 29 development tiles.

Only already assembled development vectors are read.  No neural inference,
geometry update, formal metric import, or threshold search is performed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import re
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from Code.evaluation import prepare
from Code.experiment import require_output_path
from Code.metrics import area_metrics

_spec = importlib.util.spec_from_file_location(
    "development_v2_canonical_fusion", ROOT / "Paper/scripts/evaluate_fusion_controls_20261007.py")
fusion = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fusion)

METRICS = ("area_f1", "object_f1", "boundary_f1")
CANDIDATES = ("guarded", "guarded_overlap")
ABLATIONS = ("no_consensus", "dsm_score_off", "no_contour_deformation")
BASELINES = ("sam3_native", "raw_osm", "append")
AREA_VERSION = "area_union_v2_roi_clip_first"
AREA_ORDER = "clip each polygon to ROI then union (Code.metrics.area_metrics)"
_WORKER_CONTEXT = None
REGISTRATION_METHODS = ("guarded_overlap", "restore_object", "restore_pair", "restore_partial")
REGISTRATION_FIXED_N = {"full": 586, "sparse25_s20261016": 139, "sparse10_s20261016": 60,
                        "sparse25_s20261017": 150, "sparse10_s20261017": 57, "empty": 0}
REGISTRATION_LEGACY = {"old_full": ("old_full", "final_branch"),
                       "old_osm_only": ("old_osm_only", "final"),
                       "old_consensus_off": ("old_no_consensus", "final_branch")}


def finite_json(value):
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [finite_json(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(finite_json(value), ensure_ascii=False,
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")


def source_path(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def validate_protocol(protocol, metadata):
    """Reject a formal or incomplete cohort before opening any truth layer."""
    if (protocol.get("protocol_id") != "gamof-sam3-development-v2"
            or protocol.get("phase") != "development"
            or protocol.get("region") != "Brooklyn"
            or protocol.get("allow_formal_execution") is not False):
        raise ValueError("Only the declared Brooklyn development-v2 protocol is supported")
    dev = metadata.loc[metadata.split.eq("brooklyn_dev")].copy()
    tiles = protocol.get("tiles", [])
    if (len(dev) != 29 or not dev.region.eq("Brooklyn").all()
            or len(tiles) != 29 or len(set(tiles)) != 29
            or set(map(str, tiles)) != set(dev.tile_id.astype(str))):
        raise ValueError("Exactly the unchanged 29 development tiles are required")
    if (protocol.get("candidate_configurations") != list(CANDIDATES)
            or protocol.get("ablations_full_prior_only") != list(ABLATIONS)
            or protocol.get("ablation_parent") != "guarded"
            or protocol.get("common_design", {}).get("consensus_enabled") is not True
            or protocol.get("evaluation", {}).get("primary_metrics") != list(METRICS)
            or protocol.get("selection", {}).get("numerical_comparison_tolerance") != 1e-12):
        raise ValueError("Candidate, consensus, metric or selection contract changed")
    scenarios = protocol.get("stress_scenarios", [])
    expected = [("full", 1.0, 20261016),
                ("sparse25_s20261016", 0.25, 20261016),
                ("sparse10_s20261016", 0.10, 20261016),
                ("sparse25_s20261017", 0.25, 20261017),
                ("sparse10_s20261017", 0.10, 20261017),
                ("empty", 0.0, 20261016)]
    actual = [(x.get("name"), x.get("fraction"), x.get("seed")) for x in scenarios]
    if actual != expected or any(not re.fullmatch(r"[A-Za-z0-9_]+", x[0]) for x in actual):
        raise ValueError("All six declared prior scenarios, fractions and seeds are required")
    return dev.sort_values("tile_id").reset_index(drop=True)


def input_jobs(output_root, protocol):
    """Describe every required prediction and identity/rollback invariant file."""
    output_root = Path(output_root)
    jobs = []
    for scenario in (s["name"] for s in protocol["stress_scenarios"]):
        for method in BASELINES + CANDIDATES + (ABLATIONS if scenario == "full" else ()):
            if method == "sam3_native":
                vector = output_root / "inputs/common_native.gpkg"
            elif method in ("raw_osm", "append"):
                vector = output_root / "inputs" / scenario / ("prior.gpkg" if method == "raw_osm" else "append.gpkg")
            else:
                vector = output_root / "assembled" / scenario / f"{method}.gpkg"
            invariant = (output_root / "assembled" / scenario / f"{method}.invariants.json"
                         if method in CANDIDATES + ABLATIONS else None)
            for path in (vector, invariant):
                if path is not None and not path.is_file():
                    raise FileNotFoundError(path)
            invariant_record = json.loads(invariant.read_text(encoding="utf-8")) if invariant else None
            if invariant_record is not None and invariant_record.get("status") not in {"pass", "fail", "failed"}:
                raise ValueError(f"Explicit completed invariant status required: {invariant}")
            jobs.append({"scenario": scenario, "method": method, "vector": vector,
                         "invariants_path": invariant,
                         "invariant_status": invariant_record["status"] if invariant_record else "not_applicable"})
    return jobs


def evaluate_frame(frame, truth, roi_frame, *, region="Brooklyn", method="fixture", truth_samples=None):
    """Use the same canonical area, one-to-one object and population-BF1 code."""
    crs = str(truth.crs)
    prepared = prepare(frame, crs, "building_id")
    area = area_metrics(prepared, truth, crs=crs, coverage=roi_frame, _prepared=True)
    record, matches, boundaries, _, _ = fusion.score(
        prepared, truth, roi_frame, region=region, method=method,
        fresh_area=area, with_boundaries=True, truth_samples=truth_samples,
        compute_geometry=False)
    # fusion.score's older generic fresh-area label mentions incremental union;
    # this entry always evaluates the original polygons through canonical area.
    for row in [record, *boundaries]:
        row.update(area_protocol_version=AREA_VERSION, area_operation_order=AREA_ORDER,
                   phase="development", truth="T_auto", input_tiles=29)
    if not all(math.isfinite(float(record[key])) for key in METRICS):
        raise ValueError("All three primary F1 metrics must be finite")
    return record, matches, boundaries


def _initialize_worker(truth, roi_frame, region, truth_samples):
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = (truth, roi_frame, region, truth_samples)


def _score_job(job):
    truth, roi_frame, region, truth_samples = _WORKER_CONTEXT
    frame = gpd.read_file(job["vector"])
    return evaluate_frame(frame, truth, roi_frame, region=region,
                          method=job["method"], truth_samples=truth_samples)


def select_configuration(frame, protocol):
    """Apply every-scenario noninferiority and the declared deterministic ranking."""
    scenarios = [s["name"] for s in protocol["stress_scenarios"]]
    tolerance = float(protocol["selection"]["numerical_comparison_tolerance"])
    if frame.duplicated(["scenario", "method"]).any():
        raise ValueError("Duplicate scenario/method metric rows")
    indexed = frame.set_index(["scenario", "method"])
    assessments, eligible = [], []
    for method in CANDIDATES:
        failures, comparisons, gains = [], [], []
        for scenario in scenarios:
            if (scenario, method) not in indexed.index or (scenario, "append") not in indexed.index:
                failures.append(f"{scenario}: missing metric row")
                continue
            measured, baseline = indexed.loc[(scenario, method)], indexed.loc[(scenario, "append")]
            if measured.get("invariant_status") != "pass":
                failures.append(f"{scenario}: invariants did not pass")
            for metric in METRICS:
                a, b = measured.get(metric), baseline.get(metric)
                finite = (pd.notna(a) and pd.notna(b) and math.isfinite(float(a)) and math.isfinite(float(b)))
                delta = float(a) - float(b) if finite else None
                ok = finite and delta >= -tolerance
                comparisons.append({"scenario": scenario, "metric": metric,
                                    "gain": delta, "noninferior": bool(ok)})
                if not ok:
                    failures.append(f"{scenario}/{metric}: lower than append or unavailable")
                if finite:
                    gains.append(delta)
        decision = {"method": method, "eligible": not failures, "failures": failures,
                    "minimum_primary_metric_gain": min(gains) if gains else None,
                    "comparisons": comparisons}
        assessments.append(decision)
        if not failures:
            full = indexed.loc[("full", method)]
            key = (min(gains), float(full.object_f1), float(full.boundary_f1),
                   float(full.area_f1), -CANDIDATES.index(method))
            eligible.append((key, method))
    eligible.sort(reverse=True)
    return {"status": "pass", "decision": "selected" if eligible else "no_eligible_configuration",
            "selected_configuration": eligible[0][1] if eligible else None,
            "eligible_ranked": [name for _, name in eligible], "candidate_assessments": assessments,
            "numerical_comparison_tolerance": tolerance,
            "selection_rule": protocol["selection"],
            "formal_execution_authorized": False,
            "scope": "29 development tiles only; no formal metric read"}


def run_evaluation(jobs, truth, roi_frame, protocol, output, *, workers=1, provenance=None):
    """Evaluate an already validated context; a fresh destination is mandatory."""
    if not 1 <= workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    expected = {(s["name"], method) for s in protocol["stress_scenarios"]
                for method in BASELINES + CANDIDATES + (ABLATIONS if s["name"] == "full" else ())}
    actual = [(job["scenario"], job["method"]) for job in jobs]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("A complete unique 33-row development evaluation is required")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Evaluation already exists; use a new version: {output}")
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    state = {"status": "running", "started_utc": started, "protocol": protocol,
             "provenance": provenance or {}, "formal_execution_authorized": False}
    write_json(output / "selection.json", state)
    rows = []
    truth_samples = fusion.boundary.samples(fusion.formal(truth, roi_frame.geometry.union_all()))

    def persist(job, result, *, reused=False):
        record, matches, boundaries = result
        extra = {"scenario": job["scenario"], "method": job["method"],
                 "prediction_path": source_path(job["vector"]),
                 "invariant_status": job["invariant_status"],
                 "invariants_path": source_path(job["invariants_path"]) if job["invariants_path"] else None,
                 "common_sam3_metric_reused_within_this_evaluation": reused}
        folder = output / job["scenario"] / job["method"]
        folder.mkdir(parents=True, exist_ok=False)
        values = record | extra
        write_json(folder / "metrics.json", values)
        matches.to_csv(folder / "matches.csv", index=False)
        pd.DataFrame([r | extra for r in boundaries]).to_csv(folder / "boundary.csv", index=False)
        rows.append(values)
        print(f"{job['scenario']}/{job['method']} fresh evaluation complete", flush=True)

    try:
        _initialize_worker(truth, roi_frame, protocol["region"], truth_samples)
        native_jobs = [job for job in jobs if job["method"] == "sam3_native"]
        if native_jobs:
            if len({Path(j["vector"]).resolve() for j in native_jobs}) != 1:
                raise ValueError("All independent SAM3 controls must use the same common vector")
            native = _score_job(native_jobs[0])
            for i, job in enumerate(native_jobs):
                persist(job, native, reused=i > 0)
        remaining = [job for job in jobs if job["method"] != "sam3_native"]
        if workers == 1:
            for job in remaining:
                persist(job, _score_job(job))
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_initialize_worker,
                                     initargs=(truth, roi_frame, protocol["region"], truth_samples)) as pool:
                for job, result in zip(remaining, pool.map(_score_job, remaining, chunksize=1)):
                    persist(job, result)
        metrics = pd.DataFrame(rows)
        scenario_order = {s["name"]: i for i, s in enumerate(protocol["stress_scenarios"])}
        metrics["_order"] = metrics.scenario.map(scenario_order)
        metrics = metrics.sort_values(["_order", "method"]).drop(columns="_order").reset_index(drop=True)
        metrics.to_csv(output / "metrics.csv", index=False)
        selection = state | select_configuration(metrics, protocol)
        selection.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                         metric_rows=len(metrics), workers=workers,
                         independent_sam3_evaluations=1 if native_jobs else 0)
        write_json(output / "selection.json", selection)
        return metrics, selection
    except Exception as exc:
        write_json(output / "selection.json", state | {"status": "failed", "error": str(exc),
                   "finished_utc": datetime.now(timezone.utc).isoformat()})
        raise


def geometry_iou(left, right):
    """Continuous polygon IoU; an actually absent prediction contributes zero."""
    if left is None:
        return 0.0
    intersection = left.intersection(right).area
    return float(intersection / (left.area + right.area - intersection))


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _positive_initial_anchor(geometry, truth):
    """Select by original P0 only; final geometry never determines the target."""
    choices = [(geometry_iou(geometry, truth.geometry.iloc[int(i)]), str(truth.iloc[int(i)]._id))
               for i in truth.sindex.query(geometry, predicate="intersects")]
    choices = [item for item in choices if item[0] > 0]
    return min(choices, key=lambda item: (-item[0], item[1]))[1] if choices else None


def _checked_matches(folder, method, frame, truth, roi):
    """Use existing fresh development matches, checking identities and TP IoU."""
    path = folder / "evaluation/full" / method
    metadata = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    if (metadata.get("method") != method or metadata.get("scenario") != "full"
            or metadata.get("phase") != "development" or metadata.get("truth") != "T_auto"
            or metadata.get("input_tiles") != 29 or metadata.get("area_protocol_version") != AREA_VERSION):
        raise ValueError(f"Completed fresh full-development metric context required: {path}")
    predicted = fusion.formal(frame, roi)
    matches = pd.read_csv(path / "matches.csv", dtype={"prediction_id": str, "gt_id": str})
    required = {"prediction_id", "gt_id", "object_status", "match_iou", "prediction_source"}
    if not required <= set(matches) or not matches.object_status.isin(["TP", "FP", "FN"]).all():
        raise ValueError(f"Incomplete matching table: {path}")
    pred_ids = matches.loc[matches.object_status.ne("FN"), "prediction_id"]
    gt_ids = matches.loc[matches.object_status.ne("FP"), "gt_id"]
    if (pred_ids.isna().any() or gt_ids.isna().any() or pred_ids.duplicated().any()
            or gt_ids.duplicated().any() or set(pred_ids) != set(predicted._id)
            or set(gt_ids) != set(truth._id)):
        raise ValueError(f"Matching identities differ from the original ROI populations: {path}")
    pi, ti = predicted.set_index("_id"), truth.set_index("_id")
    for row in matches.loc[matches.object_status.eq("TP")].itertuples():
        value = geometry_iou(pi.at[row.prediction_id, "geometry"], ti.at[row.gt_id, "geometry"])
        if abs(value - float(row.match_iou)) > 1e-12 or value < 0.5 - 1e-12:
            raise ValueError(f"Existing TP IoU differs from supplied vectors: {method}/{row.prediction_id}")
    counts = matches.object_status.value_counts()
    if (metadata["n_final_unique"] != len(predicted) or metadata["n_gt"] != len(truth)
            or metadata["n_matched"] != int(counts.get("TP", 0))
            or metadata["n_fp"] != int(counts.get("FP", 0))
            or metadata["n_fn"] != int(counts.get("FN", 0))):
        raise ValueError(f"Stored metrics/matches count mismatch: {path}")
    return matches, predicted


def diagnostic_tables(prior, common, frames, truth, roi_frame, matches, alternatives, *, selected):
    """Post-selection, GT-informed diagnostics only; never a decision input.

    frames/matches contain raw_osm, append and the selected method.  The guarded
    parent is supplied in frames solely for the instance-decision comparison.
    All references below are retained original-ROI T_auto objects.
    """
    roi = roi_frame.geometry.union_all()
    truth = fusion.formal(truth, roi)
    truth_index = truth.set_index("_id")
    prior_index, common_index = prior.set_index("building_id"), common.set_index("building_id")
    index = {method: frame.set_index("building_id") for method, frame in frames.items()}
    primary = ("raw_osm", "append", selected)
    if not prior.source.eq("OSM").all() or not common.source.eq("DL").all():
        raise ValueError("Original OSM and common native DL source roles required")
    for method, frame in frames.items():
        if frame.building_id.duplicated().any():
            raise ValueError(f"Repeated full-output identities: {method}")
    # Original full P0 is used here, including its outside-ROI representatives.
    coverage = fusion.overlap_fraction(truth, prior)
    cohorts = pd.DataFrame({"gt_id": truth._id, "original_p0_coverage": coverage})
    cohorts["fixed_missing"] = cohorts.original_p0_coverage.lt(0.1)
    missing = set(cohorts.loc[cohorts.fixed_missing, "gt_id"])
    initial_tp = matches["raw_osm"].loc[matches["raw_osm"].object_status.eq("TP")]
    fixed = dict(zip(initial_tp.prediction_id, initial_tp.gt_id))
    baseline_ids = set(prior_index.index)
    append_native_ids = set(index["append"].loc[index["append"].source.eq("DL")].index)
    append_osm_ids = set(index["append"].loc[index["append"].source.eq("OSM")].index)
    if append_osm_ids != baseline_ids or not append_native_ids <= set(common_index.index):
        raise ValueError("Append does not retain the same original P0 and shared native identities")
    if (any(index["append"].at[uid, "geometry"].wkb != prior_index.at[uid, "geometry"].wkb for uid in baseline_ids)
            or any(index["append"].at[uid, "geometry"].wkb != common_index.at[uid, "geometry"].wkb for uid in append_native_ids)):
        raise ValueError("Append modified an original P0/native geometry")
    expected_added, expected_alternatives = set(), {}
    for native_row in common.itertuples():
        overlaps = [str(prior.iloc[int(i)].building_id) for i in prior.sindex.query(native_row.geometry, predicate="intersects")
                    if native_row.geometry.intersection(prior.geometry.iloc[int(i)]).area > 0]
        if not overlaps:
            expected_added.add(str(native_row.building_id))
        elif len(overlaps) == 1:
            expected_alternatives.setdefault(overlaps[0], set()).add(str(native_row.building_id))
    declared_alternatives = {str(uid): {str(item["candidate_uid"]) for item in proposals}
                             for uid, proposals in alternatives.items()}
    if expected_added != append_native_ids or expected_alternatives != declared_alternatives:
        raise ValueError("Append or oracle proposals differ from the original global P0 overlap decision")
    raw_roi = set(prior.loc[prior.geometry.representative_point().covered_by(roi), "building_id"])
    inventory, identities, pairs = [], [], []
    for method in primary:
        frame, by_id = frames[method], index[method]
        formal = fusion.formal(frame, roi)
        in_roi = set(frame.loc[frame.geometry.representative_point().covered_by(roi), "building_id"])
        formal_ids, output_ids = set(formal.building_id), set(frame.building_id)
        absent = baseline_ids - output_ids
        if any(by_id.at[uid, "source"] != "OSM" for uid in baseline_ids & output_ids):
            raise ValueError(f"An original P0 identity changed source: {method}")
        tp = matches[method].loc[matches[method].object_status.eq("TP")]
        new_ids = set(formal.loc[formal.source.eq("DL"), "building_id"])
        new_tp = tp.loc[tp.prediction_id.isin(new_ids)]
        recovered_dl, recovered_all = set(new_tp.gt_id) & missing, set(tp.gt_id) & missing
        inventory.append({"method": method, "scenario": "full", "reference_n": len(truth),
            "fixed_missing_n": len(missing), "missing_definition": "original full P0 coverage < 0.1; fixed across methods",
            "all_output_n": len(frame), "formal_unique_n": len(formal), "original_prior_n": len(prior),
            "canonical_tp_n": len(tp), "object_precision": len(tp) / len(formal) if len(formal) else 0.0,
            "prior_ids_truly_deleted_n": len(absent), "prior_ids_truly_deleted": "|".join(sorted(absent)),
            "retained_prior_representative_outside_roi_n": len((baseline_ids & output_ids) - in_roi),
            "original_in_roi_prior_moved_out_n": len((raw_roi & output_ids) - in_roi),
            "original_outside_prior_moved_in_n": len(((baseline_ids - raw_roi) & output_ids) & in_roi),
            "prior_exact_duplicate_suppressed_n": len((baseline_ids & in_roi) - formal_ids),
            "appended_native_ids_truly_deleted_n": len(append_native_ids - output_ids) if method != "raw_osm" else None,
            "all_added_n": int(frame.source.eq("DL").sum()), "formal_added_n": len(new_ids),
            "added_tp_n": len(new_tp), "new_precision": ratio(len(new_tp), len(new_ids)),
            "missing_added_tp_n": len(recovered_dl), "missing_specific_precision": ratio(len(recovered_dl), len(new_ids)),
            "missing_recall_dl": ratio(len(recovered_dl), len(missing)),
            "missing_recovered_any_source_n": len(recovered_all), "missing_recall_any_source": ratio(len(recovered_all), len(missing))})
        for uid in sorted(baseline_ids):
            retained = uid in output_ids
            identities.append({"method": method, "osm_id": uid, "retained_identity": retained,
                "true_deletion": not retained, "original_representative_in_roi": uid in raw_roi,
                "current_representative_in_roi": retained and uid in in_roi,
                "current_formal_unique_object": retained and uid in formal_ids,
                "roi_excluded": retained and uid not in in_roi,
                "exact_duplicate_suppressed": retained and uid in in_roi and uid not in formal_ids})
        for uid, gt_id in sorted(fixed.items()):
            reference = truth_index.at[gt_id, "geometry"]
            before = geometry_iou(prior_index.at[uid, "geometry"], reference)
            after = geometry_iou(by_id.at[uid, "geometry"] if uid in output_ids else None, reference)
            delta = after - before
            pairs.append({"method": method, "osm_id": uid, "gt_id": gt_id, "retained_identity": uid in output_ids,
                "current_representative_in_roi": uid in in_roi, "current_formal_unique_object": uid in formal_ids,
                "original_iou": before, "final_identity_iou": after, "iou_delta": delta,
                "gain_at_least_005": delta >= 0.05, "loss_at_least_005": delta <= -0.05,
                "initial_reference_detected_any_source": gt_id in set(tp.gt_id)})
    pair_frame = pd.DataFrame(pairs)
    pair_summary = []
    for method, group in pair_frame.groupby("method", sort=False):
        pair_summary.append({"method": method, "fixed_pair_n": len(group),
            "mean_original_iou": group.original_iou.mean(), "mean_final_iou": group.final_identity_iou.mean(),
            "mean_iou_delta": group.iou_delta.mean(), "median_iou_delta": group.iou_delta.median(),
            "iou_increased_n": int(group.iou_delta.gt(1e-12).sum()),
            "iou_decreased_n": int(group.iou_delta.lt(-1e-12).sum()),
            "iou_unchanged_n": int(group.iou_delta.abs().le(1e-12).sum()),
            "continuous_comparison_tolerance": 1e-12,
            "gained_005_n": int(group.gain_at_least_005.sum()), "lost_005_n": int(group.loss_at_least_005.sum()),
            "gained_005_fraction": group.gain_at_least_005.mean(), "lost_005_fraction": group.loss_at_least_005.mean(),
            "true_deletions_n": int((~group.retained_identity).sum()),
            "retained_but_outside_roi_n": int((group.retained_identity & ~group.current_representative_in_roi).sum())})

    # A surviving alternative UID alone is insufficient: a later collision guard
    # can restore geometry without clearing all attributes from the proposal.
    marked, adopted = [], {}
    selected_frame = frames[selected]
    column = selected_frame.get("native_alternative_uid", pd.Series(index=selected_frame.index, dtype=object))
    for row in selected_frame.loc[selected_frame.source.eq("OSM") & column.notna()].itertuples():
        uid, candidate = str(row.building_id), str(row.native_alternative_uid)
        if uid not in prior_index.index or candidate not in common_index.index:
            raise ValueError("Alternative provenance references an unknown original identity/candidate")
        native_geometry = common_index.at[candidate, "geometry"]
        actual = row.geometry.equals(native_geometry)
        declared = {str(x["candidate_uid"]) for x in alternatives.get(uid, [])}
        if candidate not in declared:
            raise ValueError("Marked alternative was not a single-original-prior overlap proposal")
        marked.append({"osm_id": uid, "candidate_uid": candidate, "actually_adopted_native_geometry": actual,
                       "exact_native_wkb": row.geometry.wkb == native_geometry.wkb,
                       "final_refinement_status": getattr(row, "refinement_status", None),
                       "original_representative_in_roi": uid in raw_roi,
                       "final_representative_in_roi": row.geometry.representative_point().covered_by(roi)})
        if actual:
            adopted[uid] = candidate

    anchors = {uid: _positive_initial_anchor(prior_index.at[uid, "geometry"], truth)
               for uid in sorted(set(alternatives) | set(adopted))}

    def decision(uid, candidate, gt_id, policy):
        reference = truth_index.at[gt_id, "geometry"] if gt_id is not None else None
        values = {}
        for label, method in (("p0", "raw_osm"), ("guarded", "guarded"), ("selected", selected)):
            geometry = index[method].at[uid, "geometry"] if uid in index[method].index else None
            values[label + "_iou"] = geometry_iou(geometry, reference) if reference is not None else None
        a, b, c = (values[k + "_iou"] for k in ("p0", "guarded", "selected"))
        return {"osm_id": uid, "candidate_uid": candidate, "reference_policy": policy, "gt_id": gt_id,
            "has_anchor": gt_id is not None, "original_one_to_one_tp": uid in fixed,
            "original_tp_gt_id": fixed.get(uid), "original_representative_in_roi": uid in raw_roi,
            **values, "selected_minus_p0": c - a if c is not None else None,
            "selected_minus_guarded": c - b if c is not None else None,
            "selected_gain_005_over_p0": c - a >= 0.05 if c is not None else None,
            "selected_loss_005_over_p0": c - a <= -0.05 if c is not None else None,
            "selected_gain_005_over_guarded": c - b >= 0.05 if c is not None else None,
            "selected_loss_005_over_guarded": c - b <= -0.05 if c is not None else None}

    decisions = [decision(uid, candidate, fixed.get(uid), "original_one_to_one_tp") for uid, candidate in sorted(adopted.items())]
    anchor_decisions = [decision(uid, candidate, anchors[uid], "max_original_p0_positive_iou") for uid, candidate in sorted(adopted.items())]
    proposals, oracle_objects = [], []
    for uid, candidates in sorted(alternatives.items()):
        if uid not in prior_index.index:
            raise ValueError("Oracle target is not an original P0 identity")
        for policy, gt_id in (("original_one_to_one_tp", fixed.get(uid)),
                              ("max_original_p0_positive_iou", anchors[uid])):
            reference = truth_index.at[gt_id, "geometry"] if gt_id is not None else None
            base = decision(uid, adopted.get(uid), gt_id, policy)
            candidates_scored = []
            for candidate in candidates:
                candidate_id = str(candidate["candidate_uid"])
                if candidate_id not in common_index.index:
                    raise ValueError("Oracle proposal is not in the shared native candidate set")
                geometry = common_index.at[candidate_id, "geometry"]
                if geometry.wkb_hex != candidate["geometry_wkb"]:
                    raise ValueError("Oracle proposal differs from the original common native geometry")
                overlaps = [str(prior.iloc[int(i)].building_id) for i in prior.sindex.query(geometry, predicate="intersects")
                            if geometry.intersection(prior.geometry.iloc[int(i)]).area > 0]
                if overlaps != [uid]:
                    raise ValueError("Oracle proposal does not overlap exactly its declared original P0 target")
                value = geometry_iou(geometry, reference) if reference is not None else None
                candidates_scored.append((value, candidate_id))
                proposals.append({"osm_id": uid, "candidate_uid": candidate_id, "reference_policy": policy,
                    "gt_id": gt_id, "original_one_to_one_tp": uid in fixed, "candidate_iou": value,
                    "original_p0_iou": base["p0_iou"], "guarded_iou": base["guarded_iou"],
                    "selected_iou": base["selected_iou"], "actually_adopted": adopted.get(uid) == candidate_id,
                    "posthoc_gt_informed_not_used_for_selection": True, "runtime_gates_ignored_for_oracle": True})
            scored = [(value, candidate_id) for value, candidate_id in candidates_scored if value is not None]
            best = min(scored, key=lambda value: (-value[0], value[1])) if scored else (None, None)
            best_iou, best_id = best
            oracle_objects.append(base | {"proposal_n": len(candidates), "best_native_candidate_uid": best_id,
                "best_native_iou": best_iou, "actually_adopted_native": uid in adopted,
                "oracle_minus_p0": best_iou - base["p0_iou"] if best_iou is not None else None,
                "oracle_minus_guarded": best_iou - base["guarded_iou"] if best_iou is not None else None,
                "oracle_minus_selected": best_iou - base["selected_iou"] if best_iou is not None else None,
                "oracle_with_guarded_retention_iou": max(best_iou, base["guarded_iou"]) if best_iou is not None else None,
                "actual_equals_gt_best_native_iou": abs(base["selected_iou"] - best_iou) <= 1e-12 if best_iou is not None and uid in adopted else False,
                "posthoc_gt_informed_not_used_for_selection": True, "runtime_gates_ignored_for_oracle": True})
    oracle_frame = pd.DataFrame(oracle_objects)
    oracle_summary = []
    if len(oracle_frame):
        for policy, group in oracle_frame.groupby("reference_policy", sort=False):
            anchored = group.loc[group.has_anchor]
            possible = anchored.loc[anchored.oracle_minus_guarded.gt(1e-12)]
            used = possible.loc[possible.actually_adopted_native]
            oracle_summary.append({"reference_policy": policy, "single_prior_overlap_target_n": len(group),
                "anchored_target_n": len(anchored), "unanchored_target_n": len(group) - len(anchored),
                "oracle_improves_p0_n": int(anchored.oracle_minus_p0.gt(1e-12).sum()),
                "oracle_improves_guarded_n": len(possible),
                "oracle_improves_selected_n": int(anchored.oracle_minus_selected.gt(1e-12).sum()),
                "actually_adopted_with_anchor_n": int(anchored.actually_adopted_native.sum()),
                "oracle_better_than_guarded_and_actually_adopted_n": len(used),
                "actual_gt_iou_improves_guarded_among_oracle_beneficial_n": int(used.selected_minus_guarded.gt(1e-12).sum()),
                "actual_equals_gt_best_among_oracle_beneficial_n": int(used.actual_equals_gt_best_native_iou.sum()),
                "posthoc_gt_informed_not_used_for_selection": True, "runtime_gates_ignored_for_oracle": True})
    return {"method_inventory": pd.DataFrame(inventory), "prior_identity_accounting": pd.DataFrame(identities),
            "fixed_missing_cohort": cohorts, "fixed_prior_pairs": pair_frame,
            "fixed_prior_summary": pd.DataFrame(pair_summary),
            "native_adoption_accounting": pd.DataFrame(marked),
            "adopted_native_decisions": pd.DataFrame(decisions),
            "adopted_native_anchor_decisions": pd.DataFrame(anchor_decisions),
            "oracle_native_proposals": pd.DataFrame(proposals), "oracle_osm_summary": oracle_frame,
            "oracle_summary": pd.DataFrame(oracle_summary)}


def diagnose_development(protocol_path, output_root, supplement_output):
    """Read immutable full-development outputs; write a separate diagnostic run."""
    protocol_path, output_root = Path(protocol_path).resolve(), Path(output_root).resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    metadata = pd.read_csv(ROOT / "Dataset/metadata.csv", dtype={"tile_id": str})
    selected_metadata = validate_protocol(protocol, metadata)
    if output_root != (ROOT / protocol["output_root"]).resolve():
        raise ValueError("Diagnostic source must match the declared completed development output")
    selection = json.loads((output_root / "evaluation/selection.json").read_text(encoding="utf-8"))
    selected = selection.get("selected_configuration")
    if (selection.get("status") != "pass" or selection.get("decision") != "selected"
            or selected != "guarded_overlap" or selection.get("protocol") != protocol):
        raise ValueError("This supplement requires the completed selected guarded_overlap development configuration")
    reference = "results/study_20260929/truth/Brooklyn/truth.gpkg:T_auto"
    if protocol["evaluation"]["reference"] != reference:
        raise ValueError("The original Brooklyn T_auto reference is required")
    truth_path = ROOT / reference.rsplit(":", 1)[0]
    output = require_output_path(supplement_output, inputs=[protocol_path, output_root, truth_path, ROOT / "Dataset"])
    roi_frame = gpd.read_file(output_root / "inputs/evaluation_roi.gpkg")
    coverage = [gpd.read_file(ROOT / "Dataset" / row.dataset_path / "coverage.gpkg").to_crs(roi_frame.crs)
                for row in selected_metadata.itertuples()]
    expected_roi = gpd.GeoDataFrame(pd.concat(coverage, ignore_index=True), crs=roi_frame.crs).geometry.union_all()
    roi = roi_frame.geometry.union_all()
    if roi.symmetric_difference(expected_roi).area > 1e-5:
        raise ValueError("Diagnostic ROI differs from the original 29 development coverage")
    crs = str(roi_frame.crs)
    truth = prepare(gpd.read_file(truth_path, layer="T_auto"), crs, "building_id")
    formal_truth = fusion.formal(truth, roi)
    paths = {"raw_osm": output_root / "inputs/full/prior.gpkg", "append": output_root / "inputs/full/append.gpkg",
             "guarded": output_root / "assembled/full/guarded.gpkg", selected: output_root / "assembled/full" / f"{selected}.gpkg"}
    frames = {method: prepare(gpd.read_file(path), crs, "building_id") for method, path in paths.items()}
    common = prepare(gpd.read_file(output_root / "inputs/common_native.gpkg"), crs, "building_id")
    matches = {method: _checked_matches(output_root, method, frames[method], formal_truth, roi)[0]
               for method in ("raw_osm", "append", selected)}
    alternatives = json.loads((output_root / "inputs/full/alternatives.json").read_text(encoding="utf-8"))
    tables = diagnostic_tables(frames["raw_osm"], common, frames, truth, roi_frame, matches, alternatives, selected=selected)
    output.mkdir(parents=True, exist_ok=False)
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    write_json(output / "diagnostic_metadata.json", {"status": "pass", "phase": "development", "scenario": "full",
        "selected_method": selected, "selected_before_this_diagnostic": True,
        "gt_informed_posthoc_diagnostic_not_method_selection": True, "formal_execution_authorized": False,
        "source_root": source_path(output_root), "truth_path": source_path(truth_path), "truth_layer": "T_auto",
        "protocol_path": source_path(protocol_path), "selected_tiles": list(selected_metadata.tile_id),
        "prediction_sources": {method: source_path(path) for method, path in paths.items()},
        "existing_matches_are_the_only_matching_source": True,
        "missing_definition": "formal reference has <0.1 coverage by the original FULL P0, not a sparse scenario prior",
        "fixed_pair_policy": "Raw OSM original one-to-one TP target fixed; actual identity absence gives zero IoU; ROI exclusion is separate",
        "secondary_anchor_policy": "maximum positive initial P0 IoU over original formal references, GT ID breaks ties; no final-geometry target selection",
        "oracle_limitation": "single-original-prior-overlap proposals only; GT-best oracle ignores runtime evidence, support, topology and collision gates; no prospective improvement claim",
        "table_rows": {name: len(frame) for name, frame in tables.items()},
        "finished_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"diagnostics": source_path(output), "status": "pass",
                      "actually_adopted_native_n": len(tables["adopted_native_decisions"])}), flush=True)
    return tables


def registration_pair_statistics(frame, prior, truth, roi, initial_pairs, matches):
    """Restrict the original full-prior identity/GT pairs; never rematch them."""
    by_id, prior_ids = frame.set_index("building_id"), set(prior.building_id.astype(str))
    prior_index, references = prior.set_index("building_id"), truth.set_index("_id")
    pairs = initial_pairs.loc[initial_pairs.prediction_id.isin(prior_ids)]
    original_inside = set(prior.loc[prior.geometry.representative_point().covered_by(roi), "building_id"])
    current_inside = set(frame.loc[frame.geometry.representative_point().covered_by(roi), "building_id"])
    current_ids = set(frame.building_id.astype(str))
    detected = set(matches.loc[matches.object_status.eq("TP"), "gt_id"])
    details = []
    for pair in pairs.itertuples():
        uid, target = str(pair.prediction_id), str(pair.gt_id)
        original_iou = geometry_iou(prior_index.at[uid, "geometry"], references.at[target, "geometry"])
        if abs(original_iou - float(pair.match_iou)) > 1e-12:
            raise ValueError("Scenario P0 no longer matches the original fixed-pair geometry")
        retained = uid in current_ids
        value = geometry_iou(by_id.at[uid, "geometry"] if retained else None, references.at[target, "geometry"])
        delta = value - original_iou
        details.append({"osm_id": uid, "gt_id": target, "original_iou": original_iou,
            "final_identity_iou": value, "iou_delta": delta, "retained_identity": retained,
            "self_detected_at_05": value >= 0.5, "reference_detected_any_source": target in detected,
            "current_representative_in_roi": retained and uid in current_inside,
            "material_gain_005": delta >= 0.05, "material_loss_005": delta <= -0.05})
    n = len(details)
    values = [row["final_identity_iou"] for row in details]
    deltas = [row["iou_delta"] for row in details]
    summary = {"fixed_pair_n": n,
        "fixed_mean_original_iou": float(np.mean([row["original_iou"] for row in details])) if n else None,
        "fixed_mean_iou": float(np.mean(values)) if n else None,
        "fixed_mean_iou_delta": float(np.mean(deltas)) if n else None,
        "fixed_gained_005_n": sum(row["material_gain_005"] for row in details) if n else None,
        "fixed_lost_005_n": sum(row["material_loss_005"] for row in details) if n else None,
        "fixed_iou_increased_n": sum(value > 1e-12 for value in deltas) if n else None,
        "fixed_iou_decreased_n": sum(value < -1e-12 for value in deltas) if n else None,
        "fixed_iou_unchanged_n": sum(abs(value) <= 1e-12 for value in deltas) if n else None,
        "fixed_self_detected_n": sum(row["self_detected_at_05"] for row in details) if n else None,
        "fixed_reference_detected_any_source_n": sum(row["reference_detected_any_source"] for row in details) if n else None,
        "fixed_identity_deleted_n": sum(not row["retained_identity"] for row in details) if n else None,
        "fixed_pair_roi_exit_n": sum(row["retained_identity"] and not row["current_representative_in_roi"] for row in details) if n else None,
        "true_prior_deleted_n": len(prior_ids - current_ids),
        "prior_roi_exit_n": len((original_inside & current_ids) - current_inside),
        "retained_prior_outside_roi_n": len((prior_ids & current_ids) - current_inside)}
    return summary, details


def registration_vector_invariants(frame, baseline, declared, *, method, protocol_id, is_new, final_round=False):
    """Independently check original identities/sources/owners/native/collisions."""
    from Code.geometry import increased_overlap_pairs
    errors = []
    for key in ("identity_preserved", "original_owner_preserved", "native_geometry_preserved", "regional_collision_guard_enabled"):
        if declared.get(key) is not True:
            errors.append("assembly:" + key)
    if declared.get("status") != "pass" or declared.get("configuration_selection_used_truth") is not False:
        errors.append("assembly:completion_or_truth_use")
    if declared.get("all_stage_identity_checks_n") != 29 * 4:
        errors.append("assembly:incomplete_stage_checks")
    a, b = baseline.set_index("building_id"), frame.set_index("building_id")
    if set(a.index) != set(b.index) or not b.index.is_unique:
        errors.append("actual:identity_set")
    else:
        b = b.loc[a.index]
        if not a.source.astype(str).equals(b.source.astype(str)):
            errors.append("actual:source")
        if "owner_tile_id" not in a or "owner_tile_id" not in b or not a.owner_tile_id.astype(str).equals(b.owner_tile_id.astype(str)):
            errors.append("actual:original_owner")
        native = a.source.eq("DL")
        if any(left.wkb != right.wkb for left, right in zip(a.loc[native].geometry, b.loc[native].geometry)):
            errors.append("actual:native_geometry")
        conflicts = increased_overlap_pairs(a.geometry.to_numpy(), b.geometry.to_numpy(), .25)
        if conflicts.shape[1]:
            errors.append("actual:new_collision_against_original_B")
    guard = declared.get("registration_guard", {})
    if is_new and not final_round:
        for key, expected in (("protocol_id", protocol_id), ("mode", method),
                              ("baseline_replay_status", "pass"), ("safe_updates_preserved", True),
                              ("last_valid_fallback_preserved", True), ("no_new_conflicts", True),
                              ("consensus_enabled", True)):
            if guard.get(key) != expected:
                errors.append("registration_guard:" + key)
    if is_new and final_round:
        final = declared.get("final_round", {})
        for key, expected in (("protocol_id", protocol_id), ("mode", method),
                ("baseline_replay_status", "pass"), ("consensus_enabled", True),
                ("existing_acm_unchanged", True), ("new_nonrigid_module", False),
                ("candidate_validation_filter", False), ("method_level_merge", False),
                ("last_valid_fallback_enabled", True)):
            if final.get(key) != expected:
                errors.append("final_round:" + key)
    return {"status": "pass" if not errors else "failed", "failures": errors,
            "empty_native_equals_append": len(frame) == len(baseline) and not errors
                and baseline.source.eq("DL").all()
                and all(left.wkb == right.wkb for left, right in zip(a.geometry, b.loc[a.index].geometry))
                if set(a.index) == set(b.index) else False}


def select_registration_guard(frame, protocol):
    """Every-scenario gates precede five-nonempty-scenario append ranking."""
    methods = tuple(protocol["candidate_configurations"])
    incumbent = protocol["incumbent"]
    tolerance = float(protocol["selection"]["numerical_comparison_tolerance"])
    if frame.duplicated(["scenario", "method"]).any():
        raise ValueError("Duplicate registration-guard comparison rows")
    required = {(scene, method) for scene in REGISTRATION_FIXED_N for method in (*methods, "raw_osm", "append")}
    present = set(zip(frame.scenario, frame.method))
    if not required <= present:
        raise ValueError("Every declared scenario, candidate and baseline row is required")
    table = frame.set_index(["scenario", "method"])
    assessments, ranked = [], []
    for method in methods:
        errors, comparisons, append_gains = [], [], []
        for scene, expected_n in REGISTRATION_FIXED_N.items():
            measured, current = table.loc[(scene, method)], table.loc[(scene, incumbent)]
            append = table.loc[(scene, "append")]
            if measured.get("invariant_status") != "pass" or measured.get("consensus_enabled") != True:
                errors.append(scene + ":invariants_or_consensus")
            if measured.get("fixed_pair_n") != expected_n or current.get("fixed_pair_n") != expected_n:
                errors.append(scene + ":fixed_pair_population")
            if scene == "empty" and measured.get("empty_native_equals_append") != True:
                errors.append(scene + ":empty_native_geometry")
            if scene == "empty" and pd.notna(measured.get("fixed_mean_iou")):
                errors.append(scene + ":empty_fixed_iou_must_be_unavailable")
            for metric in METRICS:
                value, reference = measured.get(metric), (append.get(metric) if scene == "empty" else current.get(metric))
                finite = pd.notna(value) and pd.notna(reference) and math.isfinite(float(value)) and math.isfinite(float(reference))
                delta = float(value) - float(reference) if finite else None
                ok = finite and (abs(delta) <= tolerance if scene == "empty" else delta >= -tolerance)
                comparisons.append({"scenario": scene, "metric": metric, "delta_to_gate_reference": delta, "pass": bool(ok)})
                if not ok:
                    errors.append(scene + ":" + metric)
                if scene != "empty":
                    anchor = append.get(metric)
                    if not finite or pd.isna(anchor) or not math.isfinite(float(anchor)):
                        errors.append(scene + ":append_metric_unavailable")
                    else:
                        append_gains.append(float(value) - float(anchor))
            if scene != "empty":
                value, reference = measured.get("fixed_mean_iou"), current.get("fixed_mean_iou")
                ok = (pd.notna(value) and pd.notna(reference) and math.isfinite(float(value))
                      and math.isfinite(float(reference)) and float(value) >= float(reference) - tolerance)
                if not ok:
                    errors.append(scene + ":fixed_mean_iou")
                lost, old_lost = measured.get("fixed_lost_005_n"), current.get("fixed_lost_005_n")
                if pd.isna(lost) or pd.isna(old_lost) or not float(lost).is_integer() or not float(old_lost).is_integer() or not 0 <= lost <= old_lost:
                    errors.append(scene + ":material_iou_losses")
        eligible = not errors
        assessment = {"method": method, "eligible": eligible, "failures": errors,
                      "minimum_nonempty_append_gain": min(append_gains) if len(append_gains) == 15 else None,
                      "comparisons": comparisons}
        assessments.append(assessment)
        if eligible:
            full = table.loc[("full", method)]
            key = (-min(append_gains), -float(full.object_f1), -float(full.boundary_f1),
                   -float(full.area_f1), -(method == incumbent), method)
            ranked.append((key, method))
    if not next(item for item in assessments if item["method"] == incumbent)["eligible"]:
        raise ValueError("Incumbent comparison contract failed; do not select against an invalid baseline")
    ranked.sort()
    chosen = ranked[0][1]
    return {"status": "pass", "decision": "retain_incumbent" if chosen == incumbent else "new_candidate_selected",
            "selected_configuration": chosen, "eligible_ranked": [method for _, method in ranked],
            "candidate_assessments": assessments, "selection_rule": protocol["selection"],
            "ranking_scenarios": [scene for scene in REGISTRATION_FIXED_N if scene != "empty"],
            "development_batch_closed": True,
            "final_configuration_requires_user_confirmation": not protocol["selection"].get("lock_after_this_round", False),
            "final_configuration_locked": protocol["selection"].get("lock_after_this_round", False),
            "formal_execution_authorized": False, "scope": "29 development tiles only"}


def _recorded_project_path(value):
    """Resolve recorded project paths (any machine) without changing old files."""
    path = Path(value)
    if path.is_file():
        return path.resolve()
    normalized = str(value).replace("\\", "/")
    marker = "/GAMOF_Building/"
    if marker in normalized:
        path = ROOT / normalized.split(marker, 1)[1]
    elif "/results/" in normalized:
        path = ROOT / "results" / normalized.split("/results/", 1)[1]
    if not path.is_file():
        raise FileNotFoundError(value)
    return path.resolve()


def _registration_saved_result(case, frame, truth, roi):
    folder = case["source_folder"]
    record = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    matches = pd.read_csv(folder / case.get("matches_name", "matches.csv"), dtype={"prediction_id": str, "gt_id": str})
    boundaries = pd.read_csv(folder / case.get("boundary_name", "boundary.csv"))
    if (record.get("method") != case["source_method"] or record.get("phase") != "development"
            or record.get("truth") != "T_auto" or record.get("input_tiles") != 29
            or record.get("area_protocol_version") != AREA_VERSION
            or record.get("n_gt") != len(truth)):
        raise ValueError(f"Saved metric scientific context differs: {folder}")
    if case["role"] != "descriptive_legacy" and record.get("scenario") != case["scenario"]:
        raise ValueError(f"Saved scenario differs: {folder}")
    pred = fusion.formal(frame, roi)
    predicted = matches.loc[matches.object_status.ne("FN"), "prediction_id"]
    references = matches.loc[matches.object_status.ne("FP"), "gt_id"]
    if (not matches.object_status.isin(["TP", "FP", "FN"]).all() or predicted.isna().any()
            or references.isna().any() or predicted.duplicated().any() or references.duplicated().any()
            or set(predicted) != set(pred._id) or set(references) != set(truth._id)):
        raise ValueError(f"Saved matches differ from the current canonical population: {folder}")
    pi, ti = pred.set_index("_id"), truth.set_index("_id")
    for row in matches.loc[matches.object_status.eq("TP")].itertuples():
        actual = geometry_iou(pi.at[row.prediction_id, "geometry"], ti.at[row.gt_id, "geometry"])
        if abs(actual - float(row.match_iou)) > 1e-12 or actual < .5 - 1e-12:
            raise ValueError(f"Saved TP does not match source geometry: {folder}/{row.prediction_id}")
    counts = matches.object_status.value_counts()
    for key, actual in (("n_final_unique", len(pred)), ("n_matched", counts.get("TP", 0)),
                        ("n_fp", counts.get("FP", 0)), ("n_fn", counts.get("FN", 0))):
        if record.get(key) != int(actual):
            raise ValueError(f"Saved metric count differs: {folder}/{key}")
    if len(boundaries) != 3 or set(boundaries.tolerance_m) != {.5, 1., 2.}:
        raise ValueError(f"Completed canonical boundary sensitivities required: {folder}")
    primary = boundaries.loc[boundaries.tolerance_m.eq(1.)].iloc[0]
    if abs(float(primary.boundary_f1) - float(record["boundary_f1"])) > 1e-12:
        raise ValueError(f"Saved primary BF1 differs: {folder}")
    return record, matches, boundaries.to_dict("records"), frame


def _score_registration_case(case):
    truth, roi_frame, region, truth_samples = _WORKER_CONTEXT
    frame = prepare(gpd.read_file(case["vector"]), str(truth.crs), "building_id")
    record, matches, boundaries = evaluate_frame(frame, truth, roi_frame, region=region,
                                                 method=case["method"], truth_samples=truth_samples)
    return record, matches, boundaries, frame


def evaluate_registration_guard(protocol_path, output_root, *, workers=1, final_round=False):
    """Fresh new cases and traceable saved-vector controls, with no new search."""
    if not 1 <= workers <= 4:
        raise ValueError("Use one to four evaluation workers")
    protocol_path, output_root = Path(protocol_path).resolve(), Path(output_root).resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if final_round:
        from Code.experiments.sam3_backbone.development_v2 import load_final_round
        load_final_round(protocol_path)
        if (protocol.get("evaluation", {}).get("primary_metrics") != list(METRICS)
                or protocol.get("evaluation", {}).get("legacy_controls") != list(REGISTRATION_LEGACY)
                or protocol.get("evaluation", {}).get("material_iou_change") != .05
                or protocol.get("selection", {}).get("numerical_comparison_tolerance") != 1e-12):
            raise ValueError("The previous strict selection and evaluation contract must be retained")
    elif (protocol.get("protocol_id") != "gamof-registration-guard-development-v1"
            or protocol.get("phase") != "development" or protocol.get("region") != "Brooklyn"
            or protocol.get("allow_formal_execution") is not False
            or protocol.get("candidate_configurations") != list(REGISTRATION_METHODS)
            or protocol.get("new_variant_limit") != 3 or protocol.get("incumbent") != "guarded_overlap"
            or protocol.get("common_design", {}).get("consensus_enabled") is not True
            or protocol.get("evaluation", {}).get("primary_metrics") != list(METRICS)
            or protocol.get("evaluation", {}).get("legacy_controls") != list(REGISTRATION_LEGACY)
            or protocol.get("evaluation", {}).get("material_iou_change") != .05
            or protocol.get("selection", {}).get("numerical_comparison_tolerance") != 1e-12
            or protocol.get("selection", {}).get("formal_execution_authorized") is not False
            or protocol.get("selection", {}).get("final_configuration_requires_user_confirmation") is not True):
        raise ValueError("The unchanged preregistered registration-guard development contract is required")
    methods = tuple(protocol["candidate_configurations"])
    if output_root != (ROOT / protocol["output_root"]).resolve():
        raise ValueError("Output root differs from the registration-guard protocol")
    parent, supplement = (ROOT / protocol[key] for key in ("parent_results", "supplement_results"))
    parent_plan = json.loads((ROOT / protocol["parent_protocol"]).read_text(encoding="utf-8"))
    metadata = pd.read_csv(ROOT / "Dataset/metadata.csv", dtype={"tile_id": str})
    selected = validate_protocol(parent_plan, metadata)
    if list(REGISTRATION_FIXED_N) != [item["name"] for item in parent_plan["stress_scenarios"]]:
        raise ValueError("The six parent prior scenarios changed")
    parent_selection = json.loads((parent / "evaluation/selection.json").read_text(encoding="utf-8"))
    if parent_selection.get("status") != "pass" or parent_selection.get("selected_configuration") != protocol["incumbent"]:
        raise ValueError("A completed guarded_overlap incumbent is required")
    replay = json.loads((output_root / "replay_complete.json").read_text(encoding="utf-8"))
    if replay.get("status") != "pass" or replay.get("tile_scenario_checks_n") != 29 * 6:
        raise ValueError("All 174 exact unchanged-parent replays must pass before evaluation")
    execution = json.loads((output_root / "execution_complete.json").read_text(encoding="utf-8"))
    if (execution.get("status") != "pass" or execution.get("baseline_tile_jobs_n") != 174
            or execution.get("new_mechanism_tile_jobs_n") != 174 * (len(methods) - 1)
            or execution.get("formal_tiles_executed") != 0
            or execution.get("neural_inference") is not False
            or execution.get("rigid_search_rerun") is not final_round
            or execution.get("automatic_extra_variants") is not False):
        raise ValueError("The finite registration-guard execution batch must complete before fresh evaluation")
    legacy = supplement / "legacy_comparison"
    legacy_metadata = json.loads((legacy / "analysis_metadata.json").read_text(encoding="utf-8"))
    if legacy_metadata.get("status") != "pass" or legacy_metadata.get("phase") != "development" or set(legacy_metadata.get("tiles", [])) != set(parent_plan["tiles"]):
        raise ValueError("Completed common-scope legacy controls are required")
    contracts = pd.read_csv(legacy / "input_contracts.csv")
    for route, _ in REGISTRATION_LEGACY.values():
        match = contracts.loc[contracts.route.eq(route)]
        if (len(match) != 1 or match.iloc[0].prior_ids_and_wkb_equal != True
                or match.iloc[0].native_ids_and_wkb_equal != True
                or float(match.iloc[0].roi_symmetric_difference_m2) > 1e-5):
            raise ValueError("Legacy comparison original inputs are not identical")
    cases = []
    for scene in REGISTRATION_FIXED_N:
        for method in ("raw_osm", "append", *methods):
            is_new = method in methods[1:]
            vector = (output_root / "assembled" / scene / f"{method}.gpkg" if is_new else
                      parent / "inputs" / scene / ("prior.gpkg" if method == "raw_osm" else "append.gpkg")
                      if method in ("raw_osm", "append") else parent / "assembled" / scene / f"{method}.gpkg")
            case = {"scenario": scene, "method": method, "source_method": method, "vector": vector,
                    "role": "selection_candidate" if method in methods else "baseline", "fresh": is_new}
            if is_new or method == protocol["incumbent"]:
                invariant_path = vector.with_suffix(".invariants.json")
                case["declared_invariants"] = json.loads(invariant_path.read_text(encoding="utf-8"))
                case["invariants_path"] = invariant_path
            if not is_new:
                case["source_folder"] = parent / "evaluation" / scene / method
            if not vector.is_file():
                raise FileNotFoundError(vector)
            cases.append(case)
    legacy_rows = pd.read_csv(legacy / "metrics.csv")
    legacy_switches = pd.read_csv(legacy / "processing_context_and_switches.csv")
    for alias, (route, stage) in REGISTRATION_LEGACY.items():
        choices = legacy_rows.loc[legacy_rows.route.eq(route) & legacy_rows.stage.eq(stage) & legacy_rows.population.eq("all")]
        if len(choices) != 1:
            raise ValueError("Exactly one saved final legacy control is required")
        row = choices.iloc[0]
        switches = legacy_switches.loc[legacy_switches.route.eq(route)]
        if len(switches) != 29 or set(switches.tile.astype(str)) != set(parent_plan["tiles"]) or switches.consensus.nunique(dropna=False) != 1:
            raise ValueError("Legacy consensus settings need the complete development population")
        vector = _recorded_project_path(row.prediction_path)
        if "development_evaluation_" not in str(vector).replace("\\", "/"):
            raise ValueError("Legacy source is not a development prediction")
        cases.append({"scenario": "full", "method": alias, "source_method": str(row.method),
            "role": "descriptive_legacy", "fresh": False, "vector": vector,
            "consensus_enabled": bool(switches.consensus.iloc[0]),
            "source_folder": legacy / "cases" / str(row.case) / "all",
            "matches_name": "instances.csv", "boundary_name": "boundary_tolerances.csv"})
    truth_path = ROOT / "results/study_20260929/truth/Brooklyn/truth.gpkg"
    output = require_output_path(output_root / "evaluation", inputs=[parent, supplement, truth_path, ROOT / "Dataset", protocol_path])
    roi_frame = gpd.read_file(parent / "inputs/evaluation_roi.gpkg")
    coverage = [gpd.read_file(ROOT / "Dataset" / row.dataset_path / "coverage.gpkg").to_crs(roi_frame.crs)
                for row in selected.itertuples()]
    roi = roi_frame.geometry.union_all()
    if roi.symmetric_difference(gpd.GeoDataFrame(pd.concat(coverage, ignore_index=True), crs=roi_frame.crs).geometry.union_all()).area > 1e-5:
        raise ValueError("Registration-guard ROI differs from the original development coverage")
    truth = prepare(gpd.read_file(truth_path, layer="T_auto"), str(roi_frame.crs), "building_id")
    formal_truth = fusion.formal(truth, roi)
    priors = {scene: prepare(gpd.read_file(parent / "inputs" / scene / "prior.gpkg"), str(truth.crs), "building_id") for scene in REGISTRATION_FIXED_N}
    appends = {scene: prepare(gpd.read_file(parent / "inputs" / scene / "append.gpkg"), str(truth.crs), "building_id") for scene in REGISTRATION_FIXED_N}
    common = prepare(gpd.read_file(parent / "inputs/common_native.gpkg"), str(truth.crs), "building_id")
    original_matches, _ = _checked_matches(parent, "raw_osm", priors["full"], formal_truth, roi)
    initial_pairs = original_matches.loc[original_matches.object_status.eq("TP"), ["prediction_id", "gt_id", "match_iou"]].copy()
    for scene, expected in REGISTRATION_FIXED_N.items():
        fixed = initial_pairs.loc[initial_pairs.prediction_id.isin(set(priors[scene].building_id))]
        raw_matches = pd.read_csv(parent / "evaluation" / scene / "raw_osm/matches.csv", dtype={"prediction_id": str, "gt_id": str})
        actual = raw_matches.loc[raw_matches.object_status.eq("TP")]
        if len(fixed) != expected or dict(zip(fixed.prediction_id, fixed.gt_id)) != dict(zip(actual.prediction_id, actual.gt_id)):
            raise ValueError("Scenario Raw OSM correspondence differs from the original fixed full-prior pairs")
    empty = appends["empty"].set_index("building_id")
    native = common.set_index("building_id")
    if set(empty.index) != set(native.index) or any(empty.at[uid, "geometry"].wkb != native.at[uid, "geometry"].wkb for uid in empty.index):
        raise ValueError("The empty append baseline differs from independent common SAM3")
    native_metrics = json.loads((parent / "evaluation/empty/sam3_native/metrics.json").read_text(encoding="utf-8"))
    empty_metrics = json.loads((parent / "evaluation/empty/append/metrics.json").read_text(encoding="utf-8"))
    if any(abs(float(native_metrics[key]) - float(empty_metrics[key])) > 1e-12 for key in METRICS):
        raise ValueError("Empty append and independent native metrics differ")
    consensus = {}
    from Code.experiments.sam3_backbone.development_v2 import completed_job_folder
    for scene in REGISTRATION_FIXED_N:
        configs = []
        for tile in parent_plan["tiles"]:
            completed = completed_job_folder(parent, scene, "guarded_overlap", tile)
            if completed is None:
                raise ValueError(f"Completed incumbent attempt missing: {scene}/{tile}")
            configs.append(json.loads((completed / "configuration.json").read_text(encoding="utf-8")))
        consensus[scene] = all(config["alignment"].get("use_consensus") is True for config in configs)
    output.mkdir(parents=True, exist_ok=False)
    state = {"status": "running", "phase": "development", "protocol": protocol, "protocol_path": source_path(protocol_path),
             "parent_root": source_path(parent), "selected_tiles": parent_plan["tiles"],
             "fixed_pair_counts": REGISTRATION_FIXED_N, "formal_execution_authorized": False,
             "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(output / "selection.json", state)
    initial_pairs.to_csv(output / "fixed_initial_pairs.csv", index=False)
    records, pair_records = [], []

    def persist(case, result):
        record, matches, boundaries, frame = result
        stats, details = registration_pair_statistics(frame, priors[case["scenario"]], formal_truth, roi, initial_pairs, matches)
        if stats["fixed_pair_n"] != REGISTRATION_FIXED_N[case["scenario"]]:
            raise ValueError("Fixed prior population changed")
        check = {"status": "not_applicable", "failures": [], "empty_native_equals_append": False}
        if case["role"] == "selection_candidate":
            check = registration_vector_invariants(frame, appends[case["scenario"]], case["declared_invariants"],
                method=case["method"], protocol_id=protocol["protocol_id"], is_new=case["fresh"], final_round=final_round)
        extra = {"scenario": case["scenario"], "method": case["method"], "role": case["role"],
                 "prediction_path": source_path(case["vector"]), "source_method": case["source_method"],
                 "primary_metrics_fresh_in_this_run": case["fresh"],
                 "primary_metric_source": "fresh source-vector evaluation" if case["fresh"] else source_path(case["source_folder"]),
                 "invariant_status": check["status"], "invariant_failures": "|".join(check["failures"]),
                 "empty_native_equals_append": check["empty_native_equals_append"],
                 "consensus_enabled": (consensus[case["scenario"]] and (not case["fresh"] or case["declared_invariants"].get("final_round" if final_round else "registration_guard", {}).get("consensus_enabled") is True))
                    if case["role"] == "selection_candidate" else case.get("consensus_enabled")}
        combined = record | stats | extra
        folder = output / case["scenario"] / case["method"]
        folder.mkdir(parents=True, exist_ok=False)
        write_json(folder / "metrics.json", combined)
        write_json(folder / "invariant_checks.json", check)
        matches.to_csv(folder / "matches.csv", index=False)
        pd.DataFrame([row | extra for row in boundaries]).to_csv(folder / "boundary.csv", index=False)
        records.append(combined)
        pair_records.extend(row | {"scenario": case["scenario"], "method": case["method"], "role": case["role"]} for row in details)
        print(f"registration-guard {case['scenario']}/{case['method']} evaluation complete", flush=True)

    try:
        for case in (case for case in cases if not case["fresh"]):
            frame = prepare(gpd.read_file(case["vector"]), str(truth.crs), "building_id")
            if case["role"] == "descriptive_legacy":
                frame = frame.loc[(frame.source.eq("OSM") & frame.building_id.isin(set(priors["full"].building_id)))
                                  | (frame.source.eq("DL") & frame.building_id.isin(set(common.building_id)))].copy()
            persist(case, _registration_saved_result(case, frame, formal_truth, roi))
        samples = fusion.boundary.samples(formal_truth)
        new_cases = [case for case in cases if case["fresh"]]
        if workers == 1:
            _initialize_worker(truth, roi_frame, "Brooklyn", samples)
            for case in new_cases:
                persist(case, _score_registration_case(case))
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_initialize_worker,
                                     initargs=(truth, roi_frame, "Brooklyn", samples)) as pool:
                for case, result in zip(new_cases, pool.map(_score_registration_case, new_cases, chunksize=1)):
                    persist(case, result)
        comparison = pd.DataFrame(records)
        scene_order = {scene: i for i, scene in enumerate(REGISTRATION_FIXED_N)}
        method_order = {method: i for i, method in enumerate(("raw_osm", "append", *methods, *REGISTRATION_LEGACY))}
        comparison["_scene"] = comparison.scenario.map(scene_order)
        comparison["_method"] = comparison.method.map(method_order)
        comparison = comparison.sort_values(["_scene", "_method"]).drop(columns=["_scene", "_method"])
        comparison.to_csv(output / "comparison.csv", index=False)
        pd.DataFrame(pair_records).to_csv(output / "fixed_prior_pairs.csv", index=False)
        selection = state | select_registration_guard(comparison, protocol)
        selection.update(comparison_rows=len(comparison), fresh_candidate_cases=len(new_cases),
                         reused_same_protocol_cases=len(cases) - len(new_cases),
                         finished_utc=datetime.now(timezone.utc).isoformat())
        if final_round:
            chosen = selection["selected_configuration"]
            selection["configuration_lock"] = {
                "status": "locked", "method": chosen, "protocol_id": protocol["protocol_id"],
                "parent_protocol": protocol["parent_protocol"], "parameters_changed_after_selection": False,
                "mechanism": protocol["variants"].get(chosen, "unchanged guarded_overlap incumbent"),
                "roof_ring_scoring": protocol["roof_ring_scoring"] if protocol["variants"].get(chosen, {}).get("roof_ring_score") else None,
                "resolved_tile_configurations": source_path(output_root / "tiles") + "/<scenario>/" + chosen + "/<tile>/configuration.json",
                "no_more_development_variants": True, "formal_execution_requires_user_confirmation": True,
                "after_formal_evaluation": protocol["after_formal_evaluation"]}
        write_json(output / "selection.json", selection)
        return comparison, selection
    except Exception as exc:
        write_json(output / "selection.json", state | {"status": "failed", "error": str(exc),
                   "finished_utc": datetime.now(timezone.utc).isoformat()})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("evaluate", "diagnose", "registration-guard", "final-round"), default="evaluate")
    parser.add_argument("--supplement-output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args(argv)
    if args.mode in {"registration-guard", "final-round"}:
        if args.supplement_output is not None:
            parser.error("--supplement-output is not used for registration-guard mode")
        evaluate_registration_guard(args.protocol, args.output_root, workers=args.workers, final_round=args.mode == "final-round")
        return
    if args.mode == "diagnose":
        if args.supplement_output is None:
            parser.error("--supplement-output is required for diagnose mode")
        diagnose_development(args.protocol, args.output_root, args.supplement_output)
        return
    if args.supplement_output is not None:
        parser.error("--supplement-output is only valid with --mode diagnose")
    protocol_path, output_root = args.protocol.resolve(), args.output_root.resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    metadata = pd.read_csv(ROOT / "Dataset/metadata.csv", dtype={"tile_id": str})
    selected = validate_protocol(protocol, metadata)
    if output_root != (ROOT / protocol["output_root"]).resolve():
        raise ValueError("output-root must match the explicitly declared protocol output")
    expected_reference = "results/study_20260929/truth/Brooklyn/truth.gpkg:T_auto"
    if protocol["evaluation"].get("reference") != expected_reference:
        raise ValueError("Only the fixed Brooklyn T_auto reference is supported")
    truth_path = ROOT / expected_reference.rsplit(":", 1)[0]
    roi_path = output_root / "inputs/evaluation_roi.gpkg"
    jobs = input_jobs(output_root, protocol)
    output = require_output_path(output_root / "evaluation", inputs=[
        protocol_path, output_root / "inputs", output_root / "assembled", ROOT / "Dataset", truth_path])
    roi_frame = gpd.read_file(roi_path)
    if (roi_frame.crs is None or roi_frame.empty or not roi_frame.geometry.is_valid.all()
            or not roi_frame.geom_type.isin(["Polygon", "MultiPolygon"]).all()):
        raise ValueError("Valid nonempty evaluation ROI with explicit CRS required")
    coverage = [gpd.read_file(ROOT / "Dataset" / row.dataset_path / "coverage.gpkg").to_crs(roi_frame.crs)
                for row in selected.itertuples()]
    expected_roi = gpd.GeoDataFrame(pd.concat(coverage, ignore_index=True), crs=roi_frame.crs).geometry.union_all()
    if roi_frame.geometry.union_all().symmetric_difference(expected_roi).area > 1e-5:
        raise ValueError("Evaluation ROI differs from the original 29-tile coverage")
    # Truth is opened only after protocol, vector/invariant paths and original ROI checks.
    truth = prepare(gpd.read_file(truth_path, layer="T_auto"), str(roi_frame.crs), "building_id")
    run_evaluation(jobs, truth, roi_frame, protocol, output, workers=args.workers,
                   provenance={"protocol_path": source_path(protocol_path),
                               "truth_path": source_path(truth_path), "truth_layer": "T_auto",
                               "roi_path": source_path(roi_path), "selected_tiles": list(selected.tile_id),
                               "evaluation_entry": source_path(__file__)})


if __name__ == "__main__":
    main()
