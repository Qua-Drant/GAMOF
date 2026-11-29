"""独立评价模块：计算栅格面积指标、空间图连通分量二分图匹配与边界距离误差（RMSE / AHD / POLIS）"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point
from shapely.ops import unary_union

from .geometry import exact_unique, metric_crs, rings
from .metrics import area_metrics

DEFAULTS = {
    "matching_iou": 0.5,
    "boundary_spacing_m": 0.5,
    "truth_unit": "parts",
    "truth_group_field": None,
    "prediction_id_field": "building_id",
    "truth_id_field": None,
    "deduplicate": "exact",
    "bootstrap_samples": 0,
    "confidence": 0.95,
    "seed": 20260909,
    "object_boundary_policy": "complete",
    # Legacy evaluation keeps only complete polygons.  v2 explicitly uses a
    # representative-point policy for object membership while area metrics
    # still clip the union to the supplied ROI.
    "roi_object_policy": "covered_by",
}

# Geometry-only evaluation sensitivity, inherited from group_reference's
# existing geometric rules.  These are not fusion or model parameters.
PREDICTION_GROUPING_RULE = {
    "contact_ratio": 0.10,
    "min_contact_m": 1.0,
    "min_overlap_fraction": 0.10,
    "max_orientation_delta_deg": 30.0,
    "max_parts": 8,
    "max_area_m2": 2500.0,
    "max_span_m": 80.0,
}


def settings(config=None):
    """校验并补齐评价配置参数"""
    c = DEFAULTS | (config or {})
    unknown = set(c) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown evaluation settings: {unknown}")

    if c["object_boundary_policy"] not in ("complete", "reference_core"):
        raise ValueError("Unknown object boundary policy")
    if c["roi_object_policy"] not in ("covered_by", "representative_point_complete"):
        raise ValueError("Unknown ROI object policy")
    if not 0 < c["matching_iou"] <= 1 or not np.isfinite(c["boundary_spacing_m"]) or c["boundary_spacing_m"] <= 0:
        raise ValueError("matching_iou must be in (0,1]; spacing must be positive metres")
    if c["truth_unit"] not in ("parts", "grouped_buildings", "automatic_buildings") or c["deduplicate"] not in ("exact", "none"):
        raise ValueError("Explicit truth unit and deduplication policy required")
    if c["truth_unit"] == "grouped_buildings" and not c["truth_group_field"]:
        raise ValueError("Reviewed building group field required; adjacency is not a building ID")
    if not isinstance(c["bootstrap_samples"], int) or c["bootstrap_samples"] < 0 or not 0 < c["confidence"] < 1:
        raise ValueError("Invalid bootstrap settings")
    return c


def summarize(values, *, bootstrap_samples=0, confidence=0.95, seed=20260909):
    """计算样本的描述性统计量；支持使用 2D 矩阵向量化加速计算 Bootstrap 均值置信区间"""
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    out = {k: None for k in ("n", "mean", "median", "std", "p95", "mean_ci_low", "mean_ci_high")}
    out["n"] = len(x)

    if len(x):
        out.update(
            mean=float(x.mean()),
            median=float(np.median(x)),
            std=float(x.std(ddof=0)),
            p95=float(np.percentile(x, 95)),
        )
        if bootstrap_samples > 0:
            rng = np.random.default_rng(seed)
            # 2D 矩阵一次性重采样并沿列求均值，避免 Python 级循环
            boot_means = rng.choice(x, size=(bootstrap_samples, len(x)), replace=True).mean(axis=1)
            q = (1 - confidence) / 2
            low, high = np.quantile(boot_means, [q, 1 - q])
            out["mean_ci_low"], out["mean_ci_high"] = float(low), float(high)

    return out


def prepare(frame, crs, id_field):
    """规范化评价数据：投影至目标米制 CRS、向量化校验几何有效性，并生成稳定 ID"""
    metric_crs(crs)
    if frame.crs is None:
        raise ValueError("Evaluation source CRS required")

    df = frame.to_crs(crs).copy()
    geoms = df.geometry

    # 向量化几何完整性与二维面类型校验
    valid = geoms.notna() & ~geoms.is_empty & geoms.is_valid & geoms.geom_type.isin(["Polygon", "MultiPolygon"])
    if not valid.all():
        raise ValueError("Invalid evaluation polygon; repair must be explicit upstream")

    if id_field:
        if id_field not in df or df[id_field].isna().any():
            raise ValueError(f"Missing or null evaluation ID field: {id_field}")
        df["_id"] = df[id_field].astype(str)
        if df["_id"].duplicated().any() or df["_id"].str.strip().eq("").any():
            raise ValueError("Evaluation IDs must be nonempty and unique; merge tile replicas upstream")
    else:
        # 无显式 ID 时，使用几何标准 WKB 哈希生成与要素顺序解耦的稳定 ID
        df["_id"] = [hashlib.sha256(g.normalize().wkb).hexdigest() for g in geoms]

    return df.sort_values("_id", kind="stable").reset_index(drop=True)


def prediction_grouping_view(frame, coverage, *, id_field="building_id"):
    """Return a prediction-only supplemental evaluation view, never a fusion.

    Lock the ordinary representative-point ROI population and exact-topology
    deduplication before grouping complete polygons.  The returned view MUST
    NOT undergo a second ROI selection: evaluate it directly against each
    already selected, unchanged reference population.  Its area scores are
    the original full-input canonical area scores, not area scores recomputed
    from this ROI-selected object view.  Its BF1 uses unioned group boundaries
    and therefore removes internal shared boundaries.

    Only geometry, explicit IDs, projected metre CRS and coverage are read.
    No source, owner, height, reference, model score or sensor field is used.
    The input must already be globally assembled within the selected split;
    this helper neither reassigns owners nor joins different regions/splits.
    Returns (groups, membership including exact aliases, edge decisions, census).
    """
    import geopandas as gpd

    if not id_field:
        raise ValueError("Prediction grouping requires explicit stable member IDs")
    if coverage is None:
        raise ValueError("Prediction grouping requires the declared ROI")
    prepared = prepare(frame, frame.crs, id_field)
    if hasattr(coverage, "geometry"):
        if coverage.crs is None:
            raise ValueError("Prediction grouping coverage CRS required")
        roi = coverage.to_crs(prepared.crs).geometry.union_all()
    else:
        # A supplied geometry is already in the prediction's metric CRS.
        roi = coverage
    if (roi.is_empty or not roi.is_valid
            or roi.geom_type not in {"Polygon", "MultiPolygon"}):
        raise ValueError("Prediction grouping requires a valid polygonal ROI")
    eligible = prepared.loc[prepared.representative_point().covered_by(roi)].reset_index(drop=True)

    # Keep the lexically first explicit ID for exact-topology duplicates.
    # Retain every eligible original ID as an auditable alias, without hashes.
    aliases, keep = {}, []
    for i, row in eligible.iterrows():
        prior = sorted(int(j) for j in eligible.sindex.query(row.geometry)
                       if int(j) < i and eligible.geometry.iloc[int(j)].equals(row.geometry))
        uid = row["_id"]
        aliases[uid] = aliases[eligible.iloc[prior[0]]["_id"]] if prior else uid
        if not prior:
            keep.append(i)
    objects = eligible.iloc[keep].reset_index(drop=True)
    ids, geoms = list(objects["_id"]), list(objects.geometry)
    rule = PREDICTION_GROUPING_RULE.copy()

    def orientation(geometry):
        xy = np.asarray(geometry.minimum_rotated_rectangle.exterior.coords)[:, :2]
        edges = np.diff(xy, axis=0)
        edge = edges[int(np.argmax(np.linalg.norm(edges, axis=1)))]
        return float(np.degrees(np.arctan2(edge[1], edge[0])) % 90.0)

    def touching_components(geometry):
        if geometry.geom_type != "MultiPolygon":
            return False
        parts = list(geometry.geoms)
        return any(a.boundary.intersects(b.boundary)
                   for i, a in enumerate(parts) for b in parts[i + 1:])

    angles = [orientation(geometry) for geometry in geoms]
    parent, members = list(range(len(objects))), {i: [i] for i in range(len(objects))}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    decisions, candidates = [], []
    for i, a in enumerate(geoms):
        for j in sorted(int(j) for j in objects.sindex.query(a, predicate="intersects") if int(j) > i):
            b = geoms[j]
            contact = float(a.boundary.intersection(b.boundary).length)
            contact_ratio = contact / min(a.length, b.length)
            overlap = float(a.intersection(b).area / min(a.area, b.area))
            delta = abs(angles[i] - angles[j])
            delta = min(delta, 90.0 - delta)
            adjacent = ((contact >= rule["min_contact_m"] and contact_ratio >= rule["contact_ratio"])
                        or overlap >= rule["min_overlap_fraction"])
            record = {"member_a": ids[i], "member_b": ids[j], "contact_m": contact,
                      "contact_ratio": contact_ratio, "overlap_fraction": overlap,
                      "orientation_delta_deg": delta, "accepted": False,
                      "reason": "insufficient_contact_or_overlap" if not adjacent else "orientation"}
            decisions.append(record)
            if adjacent and delta <= rule["max_orientation_delta_deg"]:
                candidates.append((-(contact_ratio + overlap), i, j, len(decisions) - 1))

    # One deterministic bounded-agglomeration pass, as in group_reference.
    # Transitive chains can merge only while all aggregate caps still hold.
    for _, i, j, record_index in sorted(candidates):
        ri, rj = root(i), root(j)
        record = decisions[record_index]
        if ri == rj:
            record["reason"] = "already_same_group"
            continue
        combined = sorted(members[ri] + members[rj])
        union = unary_union([geoms[k] for k in combined])
        xmin, ymin, xmax, ymax = union.bounds
        reasons = []
        if len(combined) > rule["max_parts"]:
            reasons.append("max_parts")
        if union.area > rule["max_area_m2"]:
            reasons.append("max_area_m2")
        if max(xmax - xmin, ymax - ymin) > rule["max_span_m"]:
            reasons.append("max_span_m")
        if touching_components(union):
            reasons.append("touching_components")
        if reasons:
            record["reason"] = "+".join(reasons)
            continue
        parent[rj] = ri
        members[ri] = combined
        del members[rj]
        record.update(accepted=True, reason="accepted")

    rows, canonical_group = [], {}
    for indices in sorted(members.values(), key=lambda values: tuple(ids[i] for i in values)):
        names = [ids[i] for i in indices]
        encoded = json.dumps(names, ensure_ascii=False, separators=(",", ":"))
        group_id = "PG:" + encoded
        geometry = geoms[indices[0]] if len(indices) == 1 else unary_union([geoms[i] for i in indices])
        rows.append({"building_id": group_id, "_id": group_id,
                     "n_members": len(indices), "member_ids_json": encoded, "geometry": geometry})
        canonical_group.update({uid: group_id for uid in names})
    view = gpd.GeoDataFrame(rows, columns=["building_id", "_id", "n_members", "member_ids_json", "geometry"],
                            geometry="geometry", crs=prepared.crs)
    membership = pd.DataFrame([
        {"member_id": uid, "canonical_member_id": canonical,
         "group_id": canonical_group[canonical], "is_exact_alias": uid != canonical}
        for uid, canonical in aliases.items()
    ], columns=["member_id", "canonical_member_id", "group_id", "is_exact_alias"])
    edge_columns = ["member_a", "member_b", "contact_m", "contact_ratio", "overlap_fraction",
                    "orientation_delta_deg", "accepted", "reason"]
    edge_frame = pd.DataFrame(decisions, columns=edge_columns)
    census = {
        "prediction_view": "geometry_grouped_v1", "rule": rule,
        "input_n": len(prepared), "roi_eligible_n": len(eligible),
        "roi_excluded_n": len(prepared) - len(eligible), "exact_alias_n": len(eligible) - len(objects),
        "canonical_member_n": len(objects), "group_n": len(view),
        "group_size_distribution": {str(int(k)): int(v) for k, v in view.n_members.value_counts().sort_index().items()},
        "maximum_group_size": int(view.n_members.max()) if len(view) else 0,
        "edge_decision_counts": {str(k): int(v) for k, v in edge_frame.reason.value_counts().sort_index().items()},
        "group_exact_duplicate_n": len(view) - len(exact_unique(view)),
        "second_roi_selection_permitted": False,
        "area_origin": "original full-input canonical clip-first area scores; never recomputed from this view",
        "boundary_origin": "complete union boundary of each group, including remaining holes; internal shared edges removed",
    }
    return view, membership, edge_frame, census


def match_pairs(pred, truth, threshold):
    """
    基于空间索引筛选满足 IoU 阈值的候选对，
    按连通分量将其解耦为若干独立的局部子图，利用 Kuhn-Munkres (匈牙利) 算法求解全局最大总 IoU 匹配。
    """
    edges, neighbours = {}, {}

    for i, p in enumerate(pred.geometry):
        for j in sorted(truth.sindex.query(p, predicate="intersects")):
            j = int(j)
            t = truth.geometry.iloc[j]
            overlap = p.intersection(t).area
            iou = overlap / (p.area + t.area - overlap)
            if iou >= threshold:
                edges[i, j] = iou
                neighbours.setdefault(("p", i), set()).add(("t", j))
                neighbours.setdefault(("t", j), set()).add(("p", i))

    unseen = set(neighbours)
    result = []

    # 独立求解互不重叠的空间连通分量，降低局部指派矩阵规模
    while unseen:
        stack, comp = [min(unseen)], set()
        while stack:
            node = stack.pop()
            if node not in comp:
                comp.add(node)
                stack.extend(neighbours[node] - comp)

        unseen -= comp
        pp = sorted(i for kind, i in comp if kind == "p")
        tt = sorted(i for kind, i in comp if kind == "t")

        weights = np.zeros((len(pp), len(tt)))
        for a_idx, i in enumerate(pp):
            for b_idx, j in enumerate(tt):
                weights[a_idx, b_idx] = edges.get((i, j), 0.0)

        row_ind, col_ind = linear_sum_assignment(weights, maximize=True)
        result.extend(
            (pp[r], tt[c], float(weights[r, c]))
            for r, c in zip(row_ind, col_ind) if weights[r, c] > 0
        )

    return sorted(result)


def _orientation_angle(geometry):
    """返回细长建筑最小外接矩形最长边的无向方向角。"""
    rectangle = geometry.minimum_rotated_rectangle
    coordinates = np.asarray(rectangle.exterior.coords)[:-1, :2]
    if len(coordinates) < 4:
        return None
    edges = np.roll(coordinates, -1, axis=0) - coordinates
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    positive = lengths > 0
    if positive.sum() < 2:
        return None
    longest = int(np.argmax(lengths))
    shortest_length = float(lengths[positive].min())
    if shortest_length <= 0 or float(lengths[longest]) / shortest_length < 1.2:
        return None
    angle = np.degrees(np.arctan2(edges[longest, 1], edges[longest, 0])) % 180.0
    return float(angle)


def geometry_metrics(a, b, spacing):
    """沿边界重采样并计算边界、质心和可定义方向误差。"""
    def _distances(source, target, vertices=False):
        vals, wts = [], []
        for ring in rings(source):
            n = max(1, int(np.ceil(ring.length / spacing)))
            pts = [Point(c[:2]) for c in list(ring.coords)[:-1]] if vertices else [ring.interpolate(k * ring.length / n) for k in range(n)]
            vals.extend(p.distance(target.boundary) for p in pts)
            wts.extend([1 if vertices else ring.length / n] * len(pts))
        return np.asarray(vals), np.asarray(wts)

    da, wa = _distances(a, b)
    db, wb = _distances(b, a)
    va, _ = _distances(a, b, vertices=True)
    vb, _ = _distances(b, a, vertices=True)

    angle_a, angle_b = _orientation_angle(a), _orientation_angle(b)
    orientation_error = None
    if angle_a is not None and angle_b is not None:
        difference = abs(angle_a - angle_b) % 180.0
        orientation_error = float(min(difference, 180.0 - difference))

    return {
        "boundary_rmse": float(np.sqrt((np.average(da**2, weights=wa) + np.average(db**2, weights=wb)) / 2)),
        "ahd": float((np.average(da, weights=wa) + np.average(db, weights=wb)) / 2),
        "polis": float((va.mean() + vb.mean()) / 2),
        "centroid_distance": float(a.centroid.distance(b.centroid)),
        "orientation_error_deg": orientation_error,
    }


def evaluate(prediction, truth, *, crs, coverage=None, config=None,
             experiment_id="", region="", tile_id="scene"):
    """评测流程入口函数：参数准备后交由 evaluate_prepared 执行"""
    c = settings(config)
    p = prepare(prediction, crs, c["prediction_id_field"])
    t = prepare(truth, crs, c["truth_id_field"])
    roi = prepare(coverage, crs, None) if coverage is not None else None
    return evaluate_prepared(p, t, crs=crs, coverage=roi, config=c,
                             experiment_id=experiment_id, region=region, tile_id=tile_id)


def _height_error(prediction, truth):
    """返回匹配建筑的 roof_z-Elevation，缺失或非有限值记为 None。"""
    try:
        value = float(prediction) - float(truth)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def evaluate_prepared(p, t, *, crs, coverage, config, experiment_id, region, tile_id):
    """在已完成投影与几何准备的数据上，执行面积指标与实例级边界误差评测"""
    c = config

    # 审核分组真值融合
    if c["truth_unit"] == "grouped_buildings":
        field = c["truth_group_field"]
        if field not in t or t[field].isna().any():
            raise ValueError("Missing reviewed ground-truth building grouping")
        t = t.dissolve(by=field).reset_index()
        t["_id"] = t[field].astype(str)
        t = t.sort_values("_id").reset_index(drop=True)
        if t["_id"].duplicated().any():
            raise ValueError("Grouped building IDs collide after string conversion")

    if (p["_id"].duplicated().any() or t["_id"].duplicated().any()) and c["deduplicate"] != "exact":
        raise ValueError("Duplicate geometry-derived IDs require exact deduplication or explicit IDs")

    area = area_metrics(p, t, crs=crs, coverage=coverage, _prepared=True)
    excluded = {}

    # ROI 裁剪与边缘穿越对象过滤
    if coverage is not None:
        roi_geom = coverage.geometry.union_all()
        if roi_geom.is_empty:
            raise ValueError("Empty coverage")

        crossing = t.loc[t.intersects(roi_geom) & ~t.covered_by(roi_geom)].geometry.union_all()
        for name, frame in (("prediction", p), ("truth", t)):
            keep = frame.covered_by(roi_geom)
            if c["roi_object_policy"] == "representative_point_complete":
                keep = frame.representative_point().covered_by(roi_geom)
            if c["object_boundary_policy"] == "reference_core" and name == "prediction":
                keep = frame.representative_point().covered_by(roi_geom)
            if c["object_boundary_policy"] == "complete" and not crossing.is_empty:
                keep &= ~frame.intersects(crossing)

            excluded[name] = int((~keep).sum())
            if name == "prediction":
                p = frame.loc[keep].copy()
            else:
                t = frame.loc[keep].copy()

    # 精确拓扑去重
    duplicate_counts = {}
    for name, frame in (("prediction", p), ("truth", t)):
        uniq = exact_unique(frame)
        duplicate_counts[name] = len(frame) - len(uniq)
        if name == "prediction":
            p = uniq if c["deduplicate"] == "exact" else frame
        else:
            t = uniq if c["deduplicate"] == "exact" else frame

    p, t = p.reset_index(drop=True), t.reset_index(drop=True)
    pairs = match_pairs(p, t, c["matching_iou"])
    matched_p, matched_t = {i for i, _, _ in pairs}, {j for _, j, _ in pairs}

    # 构建逐实例评测记录 (TP, FP, FN)
    rows = []
    for i, j, iou in pairs:
        pr, gt = p.iloc[i], t.iloc[j]
        geom_errs = geometry_metrics(pr.geometry, gt.geometry, c["boundary_spacing_m"])
        rows.append({
            "experiment_id": experiment_id, "region": region, "tile_id": tile_id,
            "prediction_id": pr["_id"], "gt_id": gt["_id"], "matched": True,
            "match_iou": iou, "object_status": "TP",
            "prediction_source": pr.get("source"),
            "height": pr.get("roof_z"), "truth_elevation": gt.get("Elevation"),
            "height_error": _height_error(pr.get("roof_z"), gt.get("Elevation")),
            "density_class": gt.get("density_class"),
            "runtime": pr.get("runtime"), **geom_errs
        })

    for i in range(len(p)):
        if i not in matched_p:
            pr = p.iloc[i]
            rows.append({
                "experiment_id": experiment_id, "region": region, "tile_id": tile_id,
                "prediction_id": pr["_id"], "gt_id": None, "matched": False,
                "match_iou": None, "object_status": "FP",
                "boundary_rmse": None, "ahd": None, "polis": None,
                "centroid_distance": None, "orientation_error_deg": None,
                "prediction_source": pr.get("source"),
                "height": pr.get("roof_z"), "truth_elevation": None,
                "height_error": None, "density_class": None, "runtime": pr.get("runtime")
            })

    for j in range(len(t)):
        if j not in matched_t:
            gt = t.iloc[j]
            rows.append({
                "experiment_id": experiment_id, "region": region, "tile_id": tile_id,
                "prediction_id": None, "gt_id": gt["_id"], "matched": False,
                "match_iou": None, "object_status": "FN",
                "boundary_rmse": None, "ahd": None, "polis": None,
                "centroid_distance": None, "orientation_error_deg": None,
                "prediction_source": None,
                "height": None, "truth_elevation": gt.get("Elevation"),
                "height_error": None, "density_class": gt.get("density_class"), "runtime": None
            })

    columns = [
        "experiment_id", "region", "tile_id", "prediction_id", "gt_id", "matched",
        "match_iou", "object_status", "prediction_source", "boundary_rmse", "ahd",
        "polis", "centroid_distance", "orientation_error_deg", "height", "truth_elevation",
        "height_error", "density_class", "runtime"
    ]
    instances = pd.DataFrame(rows, columns=columns)

    n_match = len(pairs)
    safe_div = lambda num, den: float(num / den) if den else None

    result = area | {
        "protocol": "journal_v1",
        "experiment_id": experiment_id,
        "region": region,
        "tile_id": tile_id,
        "evaluation": c,
        "object_excluded": excluded,
        "object_duplicates": duplicate_counts,
        "n_gt": len(t),
        "n_final_unique": len(p),
        "n_matched": n_match,
        "n_fp": len(p) - n_match,
        "n_fn": len(t) - n_match,
        "area_precision": area["precision"],
        "area_recall": area["recall"],
        "area_f1": area["f1"],
        "global_iou": area["iou"],
        "object_precision": safe_div(n_match, len(p)),
        "object_recall": safe_div(n_match, len(t)),
        "object_f1": safe_div(2 * n_match, len(p) + len(t)),
    }

    # 汇总匹配要素的几何指标统计量
    tp_df = instances.loc[instances["matched"] == True]
    result["geometry"] = {
        name: summarize(
            tp_df[name].to_numpy(float),
            bootstrap_samples=c["bootstrap_samples"],
            confidence=c["confidence"],
            seed=c["seed"]
        )
        for name in ("match_iou", "boundary_rmse", "ahd", "polis", "centroid_distance", "orientation_error_deg")
    }

    # 单独汇总匹配建筑的屋顶支持高程误差，避免将缺失高度当作几何误差。
    height_values = pd.to_numeric(tp_df["height_error"], errors="coerce").to_numpy(float)
    height_values = height_values[np.isfinite(height_values)]
    result["height"] = {
        "n": int(len(height_values)),
        "mae": float(np.abs(height_values).mean()) if len(height_values) else None,
        "rmse": float(np.sqrt(np.mean(height_values ** 2))) if len(height_values) else None,
        "bias": float(height_values.mean()) if len(height_values) else None,
        "p95_abs": float(np.percentile(np.abs(height_values), 95)) if len(height_values) else None,
    }

    return result, instances


def write_evaluation(output, result, instances):
    """持久化保存评测 JSON、逐实例指标 CSV、区域级指标 CSV 与失败案例表"""
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
    instances.to_csv(out_dir / "instance_metrics.csv", index=False)

    flat = {k: v for k, v in result.items() if not isinstance(v, dict)}
    for group_name in ("geometry", "height"):
        for metric, stats in result.get(group_name, {}).items():
            if isinstance(stats, dict):
                flat.update({f"{metric}_{k}": v for k, v in stats.items()})
            else:
                flat[f"{group_name}_{metric}"] = stats

    pd.DataFrame([flat]).to_csv(out_dir / "region_metrics.csv", index=False)
    instances.loc[instances["object_status"] != "TP"].to_csv(out_dir / "failure_cases.csv", index=False)
