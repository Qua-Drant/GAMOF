"""Paired spatial uncertainty of completed formal maps; no pipeline execution.

This is a fixed-map contribution bootstrap.  Regional associations and nearest
boundary targets stay fixed, while the same spatial block multiplicities weight
all methods.  It measures within-scene spatial variation, not refitting or
re-matching uncertainty.  Only the requested final long-form CSV is written.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path, PurePosixPath
import sys
import unittest

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import GeometryCollection, box
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from Code.evaluation import prepare
from Code.metrics import area_metrics
from Code.experiments.sam3_backbone import evaluate_development_v2 as canonical

MAIN = "guarded_overlap"
COMPARATORS = ("append", "sam3_native", "he2023_reproduction", "no_consensus",
              "no_overlap_alternative", "no_contour_deformation", "no_dsm_score",
              "native_boundary_descriptive", "single_prior_evidence_descriptive")
REGIONS = ("Brooklyn", "DanDong", "GuangZhou")
EXPECTED_BLOCKS = {"Brooklyn": 38, "DanDong": 8, "GuangZhou": 4}
BLOCK_M = 800
REPLICATES = 2000
SEED = 20261007
METRICS = ("area_f1", "object_f1", "boundary_f1")
CONTRIBUTIONS = ("tp_area", "fp_area", "fn_area", "tp_objects", "fp_objects",
                 "fn_objects", "prediction_hit_m", "prediction_length_m",
                 "reference_hit_m", "reference_length_m")
F1_ATOL = 1e-10
LENGTH_ATOL_M = 1e-7
# GEOS version/overlay summation can shift tiny areas between TP and FP.
# Independent BK canonical recomputation differed from the saved areas by
# 2.07164e-5 m2, with F1 error 2.54e-12; GZ cell partition added 3.93e-6 m2.
# Budget at most 1e-3 m2 (10 cm2) for both area checks while independently
# retaining F1 <=1e-10, exact object counts and boundary lengths <=1e-7 m.
AREA_ATOL_M2 = 1e-3
AREA_PARTITION_ATOL_M2 = AREA_ATOL_M2
_WORKER_ROOT = None
_WORKER_CONTEXTS = {}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def recorded_path(value, result_root=None, *, project_root=ROOT):
    """Resolve recorded POSIX/Windows paths without changing the evaluator.

    A POSIX absolute path is recognized before Windows Path interpretation.
    Prefer a local results-tail mapping; existing external paths are a fallback.
    """
    text = str(value).replace("\\", "/")
    parts = PurePosixPath(text).parts
    if "results" in parts:
        i = parts.index("results")
        tail = parts[i + 1:]
        if result_root is not None and tail and tail[0] == Path(result_root).name:
            return Path(result_root).joinpath(*tail[1:]).resolve()
        return Path(project_root).joinpath("results", *tail).resolve()
    if "GAMOF_Building" in parts:
        i = parts.index("GAMOF_Building")
        return Path(project_root).joinpath(*parts[i + 1:]).resolve()
    path = Path(text)
    if path.is_absolute():
        return path.resolve()
    if PurePosixPath(text).is_absolute() or (len(text) > 1 and text[1] == ":"):
        raise ValueError(f"Unmapped recorded absolute path: {value}")
    return (Path(project_root) / path).resolve()


def spatial_blocks(roi):
    """All positive-ROI-area, zero-anchored cells, including empty cells."""
    if roi.is_empty or not roi.is_valid:
        raise ValueError("A valid, nonempty frozen ROI is required")
    x0, y0, x1, y1 = (int(np.floor(v / BLOCK_M)) for v in roi.bounds)
    keys, cells = [], []
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            cell = box(x * BLOCK_M, y * BLOCK_M,
                       (x + 1) * BLOCK_M, (y + 1) * BLOCK_M).intersection(roi)
            if cell.area > 0:
                keys.append((x, y))
                cells.append(cell)
    return keys, cells


def anchor_block(point, keys, cells):
    """Half-open grid assignment, with an exact outer-boundary tie fallback."""
    key = (int(np.floor(point.x / BLOCK_M)), int(np.floor(point.y / BLOCK_M)))
    lookup = {value: i for i, value in enumerate(keys)}
    if key in lookup:
        return lookup[key]
    # A representative point covered by the ROI can lie exactly on its outer
    # edge, where the default half-open cell has zero ROI area.  Never lose it.
    candidates = [i for i, cell in enumerate(cells) if cell.covers(point)]
    if not candidates:
        raise ValueError("A formal object representative point has no ROI block")
    return min(candidates, key=lambda i: keys[i])


def clip_first_union(frame, roi):
    """Canonical per-original-polygon intersection, then polygonal union.

    Use the full prepared input, including outside-ROI representatives whose
    polygons cross the ROI.  This mirrors Code.metrics.area_metrics.prepare.
    """
    pieces = []
    for geometry in frame.geometry:
        clipped = geometry.intersection(roi)
        if clipped.is_empty:
            continue
        if clipped.geom_type == "GeometryCollection":
            clipped = unary_union([part for part in clipped.geoms
                                   if part.geom_type in ("Polygon", "MultiPolygon")])
        if clipped.is_empty or clipped.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        if not clipped.is_valid:
            raise ValueError("No implicit geometry repair in spatial statistics")
        pieces.append(clipped)
    return gpd.GeoSeries(pieces, crs=frame.crs).union_all() if pieces else GeometryCollection()


def area_contributions(prediction_full, truth_full, roi, cells):
    p, t = clip_first_union(prediction_full, roi), clip_first_union(truth_full, roi)
    sets = (p.intersection(t), p.difference(t), t.difference(p))
    return np.asarray([[geometry.intersection(cell).area for geometry in sets]
                       for cell in cells], dtype=float)


def object_contributions(prediction, truth, matches, keys, cells):
    """Retain the actual frozen regional association; do not rematch by block."""
    p = prediction.set_index("_id").geometry
    t = truth.set_index("_id").geometry
    if not set(matches.object_status) <= {"TP", "FP", "FN"}:
        raise ValueError("Unexpected locked association status")
    pp = matches.loc[matches.object_status.isin(["TP", "FP"]), "prediction_id"]
    tt = matches.loc[matches.object_status.isin(["TP", "FN"]), "gt_id"]
    if pp.duplicated().any() or tt.duplicated().any() or set(pp) != set(p.index) or set(tt) != set(t.index):
        raise ValueError("Saved matches no longer partition the frozen formal populations")
    result = np.zeros((len(keys), 3), dtype=np.int64)
    columns = {"TP": 0, "FP": 1, "FN": 2}
    for row in matches.itertuples(index=False):
        geometry = p.loc[row.prediction_id] if row.object_status == "FP" else t.loc[row.gt_id]
        result[anchor_block(geometry.representative_point(), keys, cells), columns[row.object_status]] += 1
    return result


def boundary_direction(source, target, keys, cells):
    """Whole-object quadrature contributions against the full fixed target.

    No artificial block-cut boundaries, object unions or sample-point ROI cuts.
    Even the object's samples outside the ROI follow its representative block.
    """
    boundary = canonical.fusion.boundary
    target_view = gpd.GeoDataFrame(geometry=list(target.geometry), crs=target.crs)
    groups = [[] for _ in keys]
    for geometry in source.geometry:
        groups[anchor_block(geometry.representative_point(), keys, cells)].append(geometry)
    totals = np.zeros((len(keys), 2), dtype=float)
    sample_n = 0
    tolerance_index = list(boundary.TOLERANCES).index(1.)
    try:
        for i, geometries in enumerate(groups):
            if not geometries:
                continue
            view = gpd.GeoDataFrame(geometry=geometries, crs=source.crs)
            xy, weights = boundary.samples(view, spacing=.25)
            sample_n += len(xy)
            totals[i] = (boundary.near_lengths(xy, weights, target_view)[tolerance_index],
                         float(weights.sum()))
    finally:
        # The cache is local to this directional pass, with no inherited attrs.
        target_view.attrs.pop("_boundary_segment_tree", None)
    return totals, sample_n


def score_contributions(values):
    """F1 from weighted sums, never from averages of block-specific F1."""
    array = np.asarray(values, dtype=float)
    if array.shape[-1] != len(CONTRIBUTIONS):
        raise ValueError("Ten declared additive contributions are required")
    ta, fa, na, to, fo, no, hp, lp, ht, lt = np.moveaxis(array, -1, 0)
    def ratio(n, d):
        return np.divide(n, d, out=np.full(np.shape(d), np.nan), where=d > 0)
    area = ratio(2 * ta, 2 * ta + fa + na)
    objects = ratio(2 * to, 2 * to + fo + no)
    precision = np.divide(hp, lp, out=np.zeros(np.shape(lp)), where=lp > 0)
    recall = np.divide(ht, lt, out=np.zeros(np.shape(lt)), where=lt > 0)
    bf = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(np.shape(lp)), where=precision + recall > 0)
    bf = np.where(lp + lt > 0, bf, np.nan)
    return np.stack([area, objects, bf], axis=-1)


def paired_draws(block_n, replicates=REPLICATES):
    return np.random.default_rng(SEED).integers(0, block_n, size=(replicates, block_n))


def strict_close(actual, expected, label, *, atol, rtol=0.):
    if not np.isfinite(actual) or not np.isfinite(expected) or not np.isclose(actual, expected, atol=atol, rtol=rtol):
        raise ValueError(f"Point reproduction failed ({label}): actual={actual!r}, saved={expected!r}")


def validate_area_point(values, stored, canonical_area=None):
    """Cheap fail-fast area/canonical checks, before any boundary computation."""
    totals = np.asarray(values).sum(axis=0)[:3]
    for i, key in enumerate(("tp_area", "fp_area", "fn_area")):
        strict_close(totals[i], float(stored[key]), key, atol=AREA_PARTITION_ATOL_M2, rtol=1e-12)
        if canonical_area is not None:
            strict_close(canonical_area[key], float(stored[key]), "canonical_" + key,
                         atol=AREA_ATOL_M2, rtol=1e-12)
    denominator = 2 * totals[0] + totals[1] + totals[2]
    area_f1 = 2 * totals[0] / denominator if denominator > 0 else np.nan
    strict_close(area_f1, float(stored["area_f1"]), "area_f1", atol=F1_ATOL)
    if canonical_area is not None and "f1" in canonical_area:
        strict_close(canonical_area["f1"], float(stored["area_f1"]), "canonical_area_f1", atol=F1_ATOL)
    return area_f1


def validate_point(values, stored, *, sample_counts=None, canonical_area=None):
    totals = np.asarray(values).sum(axis=0)
    validate_area_point(values, stored, canonical_area)
    for i, key in enumerate(("n_matched", "n_fp", "n_fn"), 3):
        if int(totals[i]) != int(stored[key]) or totals[i] != int(totals[i]):
            raise ValueError(f"Frozen object count changed: {key}")
    for i, key in enumerate(("prediction_within_tolerance_length_m", "prediction_boundary_length_m",
                             "reference_within_tolerance_length_m", "reference_boundary_length_m"), 6):
        strict_close(totals[i], float(stored[key]), key, atol=LENGTH_ATOL_M)
    if sample_counts is not None:
        for actual, key in zip(sample_counts, ("prediction_samples", "reference_samples")):
            if actual != int(stored[key]):
                raise ValueError(f"Original boundary quadrature population changed: {key}")
    scores = score_contributions(totals)
    for i, metric in enumerate(METRICS):
        strict_close(scores[i], float(stored[metric]), metric, atol=F1_ATOL)
    return scores


def read_vector(value, result_root, *, crs=None, layer="", id_field="building_id", owner_tiles=None):
    frame = gpd.read_file(recorded_path(value, result_root), **({"layer": layer} if layer else {}))
    if owner_tiles is not None:
        if "owner_tile_id" not in frame:
            raise ValueError("Original selected owners are required")
        owner = frame.owner_tile_id
        missing = owner.isna() | owner.astype(str).str.strip().isin({"", "nan", "None", "<NA>"})
        frame = frame.loc[~missing & owner.astype(str).isin(set(map(str, owner_tiles)))].copy()
    return prepare(frame, crs or str(frame.crs), id_field)


def load_context(result_root, region):
    inputs = read_json(result_root / "inputs/index.json")["region_inputs"][region]
    roi_frame = gpd.read_file(recorded_path(inputs["roi_path"], result_root))
    roi = roi_frame.geometry.union_all()
    truth_full = read_vector(inputs["truth_path"], result_root, crs=str(roi_frame.crs), layer="T_auto")
    keys, cells = spatial_blocks(roi)
    if len(keys) != EXPECTED_BLOCKS[region]:
        raise ValueError(f"ROI block universe changed: {region} has {len(keys)}, expected {EXPECTED_BLOCKS[region]}")
    return {"inputs": inputs, "roi_frame": roi_frame, "roi": roi, "truth_full": truth_full,
            "truth": canonical.fusion.formal(truth_full, roi), "keys": keys, "cells": cells}


def case_contributions(result_root, row, context):
    region, method = row["region"], row["method"]
    folder = result_root / "evaluation" / region / method
    complete = read_json(folder / "complete.json")
    if complete.get("status") != "complete" or complete.get("context", {}).get("case_source") != row:
        raise ValueError(f"Saved case source/completion changed: {region}/{method}")
    stored = read_json(folder / "T_auto/single_instance/metrics.json")
    required = {"region": region, "method": method, "phase": "formal", "truth": "T_auto",
                "prediction_view": "single_instance", "role": row["role"],
                "protocol_id": "gamof-sam3-formal-v1", "tolerance_m": 1.}
    if any(stored.get(key) != value for key, value in required.items()):
        raise ValueError(f"Unexpected primary evaluation identity: {region}/{method}")
    if stored.get("selected_by_development_rule") != (method == MAIN):
        raise ValueError("Only the unchanged guarded_overlap main is development-selected")
    owner_filter = row.get("owner_filter", "")
    if owner_filter not in {"", "none", "selected_original_owner"}:
        raise ValueError("Unknown original-owner rule")
    full = read_vector(row["vector_path"], result_root, crs=str(context["roi_frame"].crs),
                       layer=row.get("vector_layer", ""), id_field=row.get("prediction_id_field") or "building_id",
                       owner_tiles=context["inputs"]["tiles"] if owner_filter == "selected_original_owner" else None)
    prediction = canonical.fusion.formal(full, context["roi"])
    truth = context["truth"]
    if len(prediction) != int(stored["n_final_unique"]) or len(truth) != int(stored["n_gt"]):
        raise ValueError("Frozen formal object population changed")
    matches = pd.read_csv(folder / "T_auto/single_instance/matches.csv", dtype=str, keep_default_na=False)
    keys, cells = context["keys"], context["cells"]
    area = area_contributions(full, context["truth_full"], context["roi"], cells)
    canonical_area = area_metrics(full, context["truth_full"], crs=str(full.crs),
                                  coverage=context["roi_frame"], _prepared=True)
    validate_area_point(area, stored, canonical_area)
    print(f"bootstrap {region}/{method}: canonical and spatial area points reproduced; boundary pass next", flush=True)
    objects = object_contributions(prediction, truth, matches, keys, cells)
    pred_b, pred_n = boundary_direction(prediction, truth, keys, cells)
    truth_b, truth_n = boundary_direction(truth, prediction, keys, cells)
    values = np.column_stack([area, objects, pred_b, truth_b])
    point = validate_point(values, stored, sample_counts=(pred_n, truth_n), canonical_area=canonical_area)
    totals = values.sum(axis=0)
    errors = {"area_partition_max_abs_error_m2": max(abs(totals[i] - stored[key])
        for i, key in enumerate(("tp_area", "fp_area", "fn_area"))),
        "canonical_area_max_abs_error_m2": max(abs(canonical_area[key] - stored[key])
        for key in ("tp_area", "fp_area", "fn_area")),
        "boundary_length_max_abs_error_m": max(abs(totals[i] - stored[key])
        for i, key in enumerate(("prediction_within_tolerance_length_m", "prediction_boundary_length_m",
            "reference_within_tolerance_length_m", "reference_boundary_length_m"), 6))}
    print(f"bootstrap {region}/{method}: all three saved point estimates reproduced", flush=True)
    return {"region": region, "method": method, "role": row["role"], "keys": keys,
            "contributions": values, "point": point, "stored": stored, "reproduction_errors": errors}


def _initialize(root):
    global _WORKER_ROOT, _WORKER_CONTEXTS
    _WORKER_ROOT, _WORKER_CONTEXTS = Path(root), {}


def _worker(row):
    region = row["region"]
    if region not in _WORKER_CONTEXTS:
        _WORKER_CONTEXTS[region] = load_context(_WORKER_ROOT, region)
    return case_contributions(_WORKER_ROOT, row, _WORKER_CONTEXTS[region])


def summarize_cases(cases):
    rows = []
    for region in REGIONS:
        region_cases = {case["method"]: case for case in cases if case["region"] == region}
        if set(region_cases) != {MAIN, *COMPARATORS}:
            raise ValueError("All preregistered primary and comparator cases are required")
        main = region_cases[MAIN]
        if main["role"] != "main":
            raise ValueError("The primary method role changed")
        n = len(main["keys"])
        if n != EXPECTED_BLOCKS[region] or any(case["keys"] != main["keys"] for case in region_cases.values()):
            raise ValueError("Methods do not share the same complete ROI grid")
        inferential = region in {"Brooklyn", "DanDong"}
        draws = paired_draws(n) if inferential else np.empty((0, n), dtype=int)
        distributions = {method: score_contributions(case["contributions"][draws].sum(axis=1))
                         for method, case in region_cases.items()} if inferential else {}
        for method in COMPARATORS:
            comparator = region_cases[method]
            delta = 100 * (main["point"] - comparator["point"])
            for i, metric in enumerate(METRICS):
                differences = 100 * (distributions[MAIN][:, i] - distributions[method][:, i]) if inferential else np.empty(0)
                finite = differences[np.isfinite(differences)]
                low, high = np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)
                rows.append({"region": region, "truth": "T_auto", "prediction_view": "single_instance",
                    "main_method": MAIN, "comparator": method, "comparator_role": comparator["role"],
                    "comparator_selected": False,
                    "comparator_descriptive_unselected": method == "single_prior_evidence_descriptive",
                    "metric": metric, "main_f1": main["stored"][metric],
                    "comparator_f1": comparator["stored"][metric],
                    "main_f1_pct": 100 * main["stored"][metric],
                    "comparator_f1_pct": 100 * comparator["stored"][metric],
                    "delta_pp": 100 * (main["stored"][metric] - comparator["stored"][metric]),
                    "ci_low_pp": low, "ci_high_pp": high, "confidence_level": .95 if inferential else np.nan,
                    "ci_status": "paired_fixed_map_spatial_percentile" if inferential else "point_only_four_blocks",
                    "valid_draws": len(finite), "bootstrap_replicates": REPLICATES if inferential else 0,
                    "block_n": n, "block_size_m": BLOCK_M, "seed": SEED,
                    "block_rule": "zero anchored 800m metric CRS; all positive-area ROI cells including empty",
                    "object_rule": "frozen regional IoU>=.5 association; TP/FN reference rep point; FP prediction rep point",
                    "area_rule": "full original inputs; per-polygon ROI clip then union; integrate global TP/FP/FN over cells",
                    "boundary_rule": "complete source object rings, .25m quadrature, 1m exact continuous targets; source rep block; fixed full target",
                    "empty_draw_rule": "all-empty metric denominator NA; no redrawing; one-sided empty F1 zero",
                    "uncertainty_scope": "within-scene fixed-map contribution variation; no rematching/refitting; pointwise intervals; no multiplicity adjustment",
                    "main_point_f1_error": main["point"][i] - main["stored"][metric],
                    "comparator_point_f1_error": comparator["point"][i] - comparator["stored"][metric],
                    **{key: max(main.get("reproduction_errors", {}).get(key, 0.),
                                comparator.get("reproduction_errors", {}).get(key, 0.))
                       for key in ("area_partition_max_abs_error_m2", "canonical_area_max_abs_error_m2",
                                   "boundary_length_max_abs_error_m")},
                    "point_reproduction": "pass", "configuration_selection": False})
                strict_close(delta[i], rows[-1]["delta_pp"], "delta_pp", atol=2e-8)
    return pd.DataFrame(rows)


def run(root, output, workers=3):
    root, output = Path(root).resolve(), Path(output).resolve()
    if not output.is_relative_to(root) or output.suffix.lower() != ".csv":
        raise ValueError("Write only the requested statistical CSV inside its formal result root")
    if not 1 <= workers <= 4:
        raise ValueError("One to four independent read-only case workers are supported")
    if output.exists():
        raise FileExistsError(f"Preserve existing statistical outputs: {output}")
    registry = pd.read_csv(root / "case_registry.csv", dtype=str, keep_default_na=False)
    if registry.duplicated(["region", "method"]).any():
        raise ValueError("Duplicate source registry cases")
    selected = registry.loc[registry.region.isin(REGIONS) & registry.method.isin((MAIN, *COMPARATORS))]
    if len(selected) != len(REGIONS) * (len(COMPARATORS) + 1):
        raise ValueError("The 30 required completed source cases are unavailable")
    jobs = selected.to_dict("records")
    if workers == 1:
        _initialize(root)
        cases = [_worker(row) for row in jobs]
    else:
        pool = ProcessPoolExecutor(max_workers=workers, initializer=_initialize, initargs=(str(root),))
        futures = {pool.submit(_worker, row): row for row in jobs}
        cases = []
        try:
            for future in as_completed(futures):
                row = futures[future]
                try:
                    cases.append(future.result())
                except BaseException as error:
                    print(f"bootstrap FAILED {row['region']}/{row['method']}: {error}",
                          file=sys.stderr, flush=True)
                    raise
        except BaseException:
            for pending in futures:
                pending.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)
    locks = {case["stored"].get("configuration_lockset_fingerprint") for case in cases}
    if len(locks) != 1 or None in locks:
        raise ValueError("Completed cases do not share the unchanged configuration lock")
    result = summarize_cases(cases)
    if len(result) != 81 or result.duplicated(["region", "comparator", "metric"]).any():
        raise AssertionError("Expected 3 regions x 9 comparators x 3 metrics")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Saved {len(result)} paired F1 rows: {output}", flush=True)
    return result


class BootstrapSyntheticTests(unittest.TestCase):
    """Synthetic checks only; callable with unittest, no real experiment reads."""

    @staticmethod
    def frame(geometries, ids=None):
        ids = ids if ids is not None else [f"id{i}" for i in range(len(geometries))]
        return gpd.GeoDataFrame({"building_id": ids, "_id": ids}, geometry=geometries, crs="EPSG:32618")

    def test_posix_results_paths_map_on_windows_without_evaluator_mutation(self):
        project = ROOT / "scratch" / "bootstrap_synthetic_project"
        result = project / "results" / "formal"
        self.assertEqual(recorded_path("/data/recorded/results/formal/a.gpkg", result, project_root=project), result / "a.gpkg")
        self.assertEqual(recorded_path("/data/recorded/results/old/b.gpkg", result, project_root=project), project / "results/old/b.gpkg")

    def test_grid_retains_empty_cells_and_exact_outer_boundary(self):
        keys, cells = spatial_blocks(box(0, 0, 1600, 800))
        self.assertEqual(keys, [(0, 0), (1, 0)])
        self.assertEqual(anchor_block(box(1599, 1, 1601, 3).centroid, keys, cells), 1)
        self.assertTrue(np.array_equal(paired_draws(2, 20), paired_draws(2, 20)))
        self.assertTrue(np.any(paired_draws(2, 20)[:, 0] == paired_draws(2, 20)[:, 1]))

    def test_area_full_input_keeps_crossing_polygon_with_outside_representative(self):
        roi = box(0, 0, 1600, 800)
        p = self.frame([box(-50, 10, 10, 20), box(790, 10, 810, 20)])
        t = self.frame([box(0, 10, 10, 20), box(790, 10, 810, 20)])
        _, cells = spatial_blocks(roi)
        value = area_contributions(p, t, roi, cells).sum(axis=0)
        np.testing.assert_allclose(value, [300, 0, 0], atol=1e-12)
        self.assertEqual(len(canonical.fusion.formal(p, roi)), 1)

    def test_cross_block_tp_stays_one_global_match(self):
        roi = box(0, 0, 1600, 800)
        p = self.frame([box(790, 10, 830, 30)], ["p"])
        t = self.frame([box(770, 10, 810, 30)], ["t"])
        matches = pd.DataFrame([dict(prediction_id="p", gt_id="t", object_status="TP")])
        keys, cells = spatial_blocks(roi)
        counts = object_contributions(p, t, matches, keys, cells)
        np.testing.assert_array_equal(counts, [[1, 0, 0], [0, 0, 0]])

    def test_complete_boundary_outside_roi_and_holes_reproduce_canonical(self):
        from shapely.geometry import Polygon
        roi = box(0, 0, 1600, 800)
        shape = Polygon(box(-10, 10, 30, 50).exterior.coords, [box(5, 20, 10, 25).exterior.coords])
        p, t = self.frame([shape]), self.frame([box(0, 10, 40, 50)])
        keys, cells = spatial_blocks(roi)
        ph, pn = boundary_direction(p, t, keys, cells)
        th, tn = boundary_direction(t, p, keys, cells)
        canonical_row = next(row for row in canonical.fusion.boundary.boundary_scores(p, t) if row["tolerance_m"] == 1)
        for actual, key in zip(np.r_[ph.sum(axis=0), th.sum(axis=0)],
            ["prediction_within_tolerance_length_m", "prediction_boundary_length_m",
             "reference_within_tolerance_length_m", "reference_boundary_length_m"]):
            self.assertAlmostEqual(actual, canonical_row[key], places=10)
        self.assertEqual(pn, canonical_row["prediction_samples"])
        self.assertEqual(tn, canonical_row["reference_samples"])
        self.assertFalse("_boundary_segment_tree" in p.attrs or "_boundary_segment_tree" in t.attrs)

    def test_empty_draws_stay_na_and_f1_uses_pooled_contributions(self):
        empty = np.zeros((1, 10))
        self.assertTrue(np.isnan(score_contributions(empty)).all())
        one_sided = np.array([[0, 1, 0, 0, 1, 0, 0, 10, 0, 0]], dtype=float)
        np.testing.assert_array_equal(score_contributions(one_sided), [[0, 0, 0]])
        blocks = np.array([[10, 0, 0, 1, 0, 0, 10, 10, 10, 10],
                           [0, 90, 0, 0, 9, 0, 0, 90, 0, 90]], dtype=float)
        np.testing.assert_allclose(score_contributions(blocks.sum(axis=0)), [2/11, 2/11, .1])
        self.assertNotAlmostEqual(score_contributions(blocks.sum(axis=0))[0], np.mean(score_contributions(blocks)[:, 0]))

    def test_point_mismatch_raises_instead_of_replacing_saved_metrics(self):
        values = np.array([[10, 0, 0, 1, 0, 0, 10, 10, 10, 10]], dtype=float)
        stored = dict(tp_area=10, fp_area=0, fn_area=0, n_matched=1, n_fp=0, n_fn=0,
                      prediction_within_tolerance_length_m=10, prediction_boundary_length_m=10,
                      reference_within_tolerance_length_m=10, reference_boundary_length_m=10,
                      area_f1=1, object_f1=1, boundary_f1=1)
        np.testing.assert_array_equal(validate_point(values, stored), [1, 1, 1])
        with self.assertRaisesRegex(ValueError, "Point reproduction failed"):
            validate_point(values, stored | {"boundary_f1": .5})

    def test_all_comparisons_use_same_draws_keep_empty_replicates_and_label_A(self):
        cases = []
        roles = {MAIN: "main", "append": "baseline", "sam3_native": "baseline",
                 "he2023_reproduction": "prior_guided_late",
                 "native_boundary_descriptive": "descriptive_boundary",
                 "single_prior_evidence_descriptive": "descriptive_unselected"}
        for region in REGIONS:
            values = np.zeros((EXPECTED_BLOCKS[region], 10))
            values[0] = [10, 0, 0, 1, 0, 0, 10, 10, 10, 10]
            point = score_contributions(values.sum(axis=0))
            for method in (MAIN, *COMPARATORS):
                cases.append(dict(region=region, method=method, role=roles.get(method, "ablation"),
                    keys=[(i, 0) for i in range(len(values))], contributions=values,
                    point=point, stored=dict(zip(METRICS, point))))
        rows = summarize_cases(cases)
        self.assertEqual(len(rows), 81)
        inferential = rows.loc[rows.region.ne("GuangZhou")]
        np.testing.assert_array_equal(inferential.ci_low_pp.to_numpy(), np.zeros(len(inferential)))
        np.testing.assert_array_equal(inferential.ci_high_pp.to_numpy(), np.zeros(len(inferential)))
        self.assertTrue(inferential.valid_draws.between(1, REPLICATES - 1).all())
        self.assertTrue(rows.loc[rows.region.eq("GuangZhou"), "ci_low_pp"].isna().all())
        self.assertTrue(rows.loc[rows.comparator.eq("single_prior_evidence_descriptive"), "comparator_descriptive_unselected"].all())

    def test_area_numerical_budget_keeps_regional_and_F1_checks_strict(self):
        values = np.array([[1e6, 5e-6, 0, 1, 0, 0, 10, 10, 10, 10]])
        stored = dict(tp_area=1e6, fp_area=0, fn_area=0, n_matched=1, n_fp=0, n_fn=0,
                      prediction_within_tolerance_length_m=10, prediction_boundary_length_m=10,
                      reference_within_tolerance_length_m=10, reference_boundary_length_m=10,
                      area_f1=1, object_f1=1, boundary_f1=1)
        validate_point(values, stored, canonical_area=stored)
        validate_point(values, stored, canonical_area=stored | {"fp_area": 5e-4})
        with self.assertRaisesRegex(ValueError, "canonical_fp_area"):
            validate_point(values, stored, canonical_area=stored | {"fp_area": 5e-3})
        with self.assertRaisesRegex(ValueError, "area_f1"):
            validate_point(values, stored | {"area_f1": .999999})

    def test_bad_area_fails_before_expensive_boundary_pass(self):
        from unittest.mock import patch
        frame = self.frame([box(10, 10, 20, 20)])
        roi = box(0, 0, 800, 800)
        keys, cells = spatial_blocks(roi)
        context = dict(roi_frame=gpd.GeoDataFrame(geometry=[roi], crs=frame.crs), roi=roi,
                       truth_full=frame, truth=frame, keys=keys, cells=cells, inputs={})
        row = dict(region="Brooklyn", method=MAIN, role="main", vector_path="synthetic")
        stored = dict(region="Brooklyn", method=MAIN, role="main", phase="formal", truth="T_auto",
                      prediction_view="single_instance", protocol_id="gamof-sam3-formal-v1", tolerance_m=1.,
                      selected_by_development_rule=True, n_final_unique=1, n_gt=1,
                      tp_area=101., fp_area=0., fn_area=0., area_f1=1.)
        complete = dict(status="complete", context=dict(case_source=row))
        module = sys.modules[__name__]
        with patch.object(module, "read_json", side_effect=[complete, stored]), \
             patch.object(module, "read_vector", return_value=frame), \
             patch.object(pd, "read_csv", return_value=pd.DataFrame()), \
             patch.object(module, "boundary_direction") as expensive:
            with self.assertRaisesRegex(ValueError, "Point reproduction failed"):
                case_contributions(ROOT, row, context)
            expensive.assert_not_called()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    run(args.root, args.output, args.workers)


if __name__ == "__main__":
    main()
