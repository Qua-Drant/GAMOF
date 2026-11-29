"""Build GAMOF 400 m tiles from user-supplied optical imagery (with RPCs), a DSM and OSM.

Public, generalised version of the preprocessing used for the paper dataset:
- 400 m ownership grid: unique object ownership and the formal evaluation extent;
- 48 m processing context: image/DSM/vector context only;
- optional contiguous grid-band dev/test split (deterministic, no random numbers);
- OSM footprints keep full geometry (never clipped at tile borders) and are counted once
  through owner_tile_id.
Reference-annotation handling is intentionally not included.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import Affine, RPCTransformer
from rasterio.warp import transform
from rasterio.windows import Window, from_bounds
from shapely import (
    intersection_all,
    make_valid,
    orient_polygons,
    remove_repeated_points,
    set_precision,
)
from shapely.errors import GEOSException
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import transform as geometry_transform
from shapely.ops import unary_union

# 脚本既可以放在项目根目录，也可以放在 <project>/preprocess/ 目录。
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "preprocess" else SCRIPT_DIR
sys.path.insert(0, str(ROOT))

from preprocess.tools import gray, orientation, polygonal, rpc_pixels

TILE_SIZE_M = 400.0
CONTEXT_MARGIN_M = 48.0
MIN_ROI_INTERSECTION_M2 = 100.0

BOUNDARY_SAMPLE_M = 5.0
HEIGHT_MARGIN_M = 50.0
SENSOR_GUARD_PX = 4
MAX_RADIOMETRY_SAMPLES = 200_000
DATASET_VERSION = "standalone_raw_v1"



# -----------------------------------------------------------------------------
# 几何清洗与建筑部件聚类
# -----------------------------------------------------------------------------


def has_touching_parts(geometry):
    """检测 MultiPolygon 子面之间是否发生边界接触。"""
    if geometry.geom_type != "MultiPolygon":
        return False
    parts = list(geometry.geoms)
    return any(
        a.boundary.intersects(b.boundary)
        for i, a in enumerate(parts)
        for b in parts[i + 1 :]
    )


def remove_degenerate_rings(geometry, minimum_area=1e-4):
    """移除面积过小的退化面与孔洞。"""
    parts = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
    cleaned = []
    for part in parts:
        if part.area <= minimum_area:
            continue
        holes = [ring.coords for ring in part.interiors if Polygon(ring).area > minimum_area]
        candidate = Polygon(part.exterior.coords, holes)
        if candidate.is_valid and candidate.area > minimum_area:
            cleaned.append(candidate)

    if not cleaned:
        return None
    return unary_union(cleaned) if len(cleaned) > 1 else cleaned[0]


def add_elevation_z(geometry, elevation):
    """在参考高程有效时，为二维几何补充统一 Z 值。"""
    if geometry.has_z or not np.isfinite(elevation):
        return geometry

    def with_z(x, y, z=None):
        return x, y, np.full_like(np.asarray(x, dtype=float), elevation)

    return geometry_transform(with_z, geometry)


def clean_geom(geometry, grid_size=0.001, min_area=1e-4, elevation=np.nan):
    """修复拓扑、吸附精度、去重复点和退化环，并统一面环方向。"""
    if geometry is None or geometry.is_empty:
        return None

    try:
        cleaned = polygonal(make_valid(add_elevation_z(geometry, elevation)))
    except GEOSException:
        return None
    if cleaned is None or cleaned.is_empty:
        return None

    try:
        cleaned = polygonal(
            set_precision(cleaned, grid_size=grid_size, mode="valid_output")
        )
    except GEOSException:
        try:
            cleaned = polygonal(make_valid(cleaned))
            cleaned = polygonal(
                set_precision(cleaned, grid_size=grid_size, mode="valid_output")
            )
        except GEOSException:
            cleaned = polygonal(make_valid(cleaned))

    if cleaned is None or cleaned.is_empty or cleaned.area <= min_area:
        return None

    cleaned = remove_repeated_points(cleaned, tolerance=grid_size)
    cleaned = remove_degenerate_rings(cleaned, minimum_area=min_area)
    if cleaned is None or cleaned.is_empty:
        return None
    return orient_polygons(cleaned, exterior_cw=False)


def group_reference(
    parts,
    *,
    contact_ratio=0.10,
    min_contact_m=1.0,
    max_height_delta_m=15,
    max_orientation_delta_deg=30,
    max_parts=8,
    max_area_m2=2500,
    max_span_m=80,
):
    """按共墙、方向、高程和整体尺度约束，将建筑部件聚合为对象。"""
    if parts.empty:
        return gpd.GeoDataFrame(
            {
                "building_id": [],
                "group_id": [],
                "n_parts": [],
                "Elevation": [],
            },
            geometry=[],
            crs=parts.crs,
        )

    parts = parts.sort_values("part_id").reset_index(drop=True)
    geoms = list(parts.geometry)
    angles = [orientation(geometry) for geometry in geoms]

    parent = list(range(len(parts)))
    members = {index: [index] for index in parent}

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    idx_a, idx_b = parts.sindex.query(geoms, predicate="intersects")
    candidates = []

    for i, j in zip(idx_a, idx_b):
        i, j = int(i), int(j)
        if j <= i:
            continue

        a, b = geoms[i], geoms[j]
        contact = a.boundary.intersection(b.boundary).length
        overlap = a.intersection(b).area / min(a.area, b.area)
        ratio = contact / min(a.length, b.length)

        delta = abs(angles[i] - angles[j])
        delta = min(delta, 90 - delta)

        za, zb = parts.Elevation.iloc[i], parts.Elevation.iloc[j]
        dz = abs(za - zb) if np.isfinite(za) and np.isfinite(zb) else None

        accepted = (
            ((contact >= min_contact_m and ratio >= contact_ratio) or overlap >= 0.1)
            and delta <= max_orientation_delta_deg
            and (dz is None or dz <= max_height_delta_m)
        )
        if accepted:
            candidates.append((-(ratio + overlap), i, j))

    for _, i, j in sorted(candidates):
        root_a, root_b = root(i), root(j)
        if root_a == root_b:
            continue

        merged_ids = members[root_a] + members[root_b]
        merged_geometry = unary_union([geoms[index] for index in merged_ids])
        xmin, ymin, xmax, ymax = merged_geometry.bounds

        if (
            len(merged_ids) > max_parts
            or merged_geometry.area > max_area_m2
            or max(xmax - xmin, ymax - ymin) > max_span_m
            or has_touching_parts(merged_geometry)
        ):
            continue

        parent[root_b] = root_a
        members[root_a] = merged_ids
        del members[root_b]

    rows = []
    for ids in members.values():
        names = sorted(parts.part_id.iloc[ids])
        group_id = hashlib.sha256("|".join(names).encode()).hexdigest()[:12]
        geometry = unary_union([geoms[index] for index in ids])
        elevations = parts.Elevation.iloc[ids].to_numpy(float)

        output_parts = list(geometry.geoms) if has_touching_parts(geometry) else [geometry]
        for part_index, output_geometry in enumerate(output_parts):
            building_id = (
                group_id
                if len(output_parts) == 1
                else f"{group_id}_{part_index}"
            )
            if output_geometry.geom_type == "Polygon":
                output_geometry = MultiPolygon([output_geometry])
            output_geometry = orient_polygons(output_geometry, exterior_cw=False)

            rows.append(
                {
                    "building_id": building_id,
                    "group_id": group_id,
                    "n_parts": 1 if len(output_parts) > 1 else len(ids),
                    "Elevation": float(np.nanmax(elevations))
                    if np.isfinite(elevations).any()
                    else np.nan,
                    "geometry": output_geometry,
                }
            )

    return gpd.GeoDataFrame(rows, geometry="geometry", crs=parts.crs)


# -----------------------------------------------------------------------------
# 原始数据读取与空间划分
# -----------------------------------------------------------------------------


def _write_gpkg(frame: gpd.GeoDataFrame, path: Path, layer: str):
    """覆盖写出单图层 GeoPackage。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    frame.to_file(path, layer=layer, driver="GPKG", index=False, engine="pyogrio")


def _read_roi(path: Path, region: str, crs: str) -> tuple[gpd.GeoDataFrame, object]:
    """Read a single-feature ROI polygon and project it to the regional metric CRS."""
    frame = gpd.read_file(path).to_crs(crs)
    geometries = frame.geometry.dropna()
    if len(geometries) != 1:
        raise ValueError(f"ROI must contain exactly one feature: {path.name}")

    roi = geometries.iloc[0]
    if (
        roi.is_empty
        or not roi.is_valid
        or roi.geom_type not in ("Polygon", "MultiPolygon")
    ):
        raise ValueError(f"Invalid ROI geometry: {path.name}")

    roi_frame = gpd.GeoDataFrame(
        {"region": [region], "source": [path.name]},
        geometry=[roi],
        crs=crs,
    )
    return roi_frame, roi


def _grid_anchor(roi) -> tuple[float, float]:
    """将 ROI 左下角向全局 400 m 网格取整，得到确定性的网格锚点。"""
    xmin, ymin, _, _ = roi.bounds
    return (
        math.floor(xmin / TILE_SIZE_M) * TILE_SIZE_M,
        math.floor(ymin / TILE_SIZE_M) * TILE_SIZE_M,
    )


def _assign_band_split(
    tiles: gpd.GeoDataFrame, region: str, dev_fraction: float
) -> tuple[gpd.GeoDataFrame, dict]:
    """将区域按连续空间带划分为约 dev_fraction 的 dev 和其余 test。

    选择拥有更多网格带的轴作为切分方向，并在完整网格带之间寻找最接近
    20% tile 数量的切点。这样划分完全由 ROI 和固定网格决定，不依赖随机数。
    """
    if len(tiles) < 2:
        raise ValueError("A dev/test split requires at least two ownership tiles")

    axis = "ix" if tiles.ix.nunique() >= tiles.iy.nunique() else "iy"
    counts = tiles.groupby(axis).size().sort_index()
    if len(counts) < 2:
        # 极端狭长 ROI 时切换到另一轴。
        axis = "iy" if axis == "ix" else "ix"
        counts = tiles.groupby(axis).size().sort_index()
    if len(counts) < 2:
        raise ValueError("ROI cannot be spatially separated into dev/test bands")

    target = len(tiles) * dev_fraction
    cumulative = counts.cumsum().iloc[:-1]
    split_position = int(np.argmin(np.abs(cumulative.to_numpy(dtype=float) - target))) + 1
    dev_values = set(counts.index[:split_position].tolist())

    result = tiles.copy()
    result["split"] = np.where(
        result[axis].isin(dev_values), f"{region.lower()}_dev", f"{region.lower()}_test"
    )

    details = {
        "strategy": "contiguous_grid_band",
        "axis": axis,
        "dev_fraction_target": dev_fraction,
        "dev_tiles": int(result.split.str.endswith("_dev").sum()),
        "test_tiles": int(result.split.str.endswith("_test").sum()),
        "dev_fraction_actual": float(result.split.str.endswith("_dev").mean()),
        "dev_grid_values": sorted(int(value) for value in dev_values),
    }
    return result, details


def _build_tiles(
    region: str, prefix: str, crs: str, roi, dev_fraction: float = 0.0
) -> tuple[gpd.GeoDataFrame, dict]:
    """生成 ownership 网格和 processing extent，并直接完成正式数据划分。"""
    x0, y0 = _grid_anchor(roi)
    xmin, ymin, xmax, ymax = roi.bounds
    ix_min = math.floor((xmin - x0) / TILE_SIZE_M)
    iy_min = math.floor((ymin - y0) / TILE_SIZE_M)
    ix_max = math.ceil((xmax - x0) / TILE_SIZE_M)
    iy_max = math.ceil((ymax - y0) / TILE_SIZE_M)

    records = []
    for ix in range(ix_min, ix_max):
        for iy in range(iy_min, iy_max):
            cell = box(
                x0 + ix * TILE_SIZE_M,
                y0 + iy * TILE_SIZE_M,
                x0 + (ix + 1) * TILE_SIZE_M,
                y0 + (iy + 1) * TILE_SIZE_M,
            )
            ownership = cell.intersection(roi)
            if ownership.is_empty or ownership.area < MIN_ROI_INTERSECTION_M2:
                continue

            # processing extent 可跨越 ownership 边界，只用于提供上下文；
            # 正式对象归属仍由 ownership cell 决定。
            processing = box(
                cell.bounds[0] - CONTEXT_MARGIN_M,
                cell.bounds[1] - CONTEXT_MARGIN_M,
                cell.bounds[2] + CONTEXT_MARGIN_M,
                cell.bounds[3] + CONTEXT_MARGIN_M,
            )
            records.append(
                {
                    "region": region,
                    "ix": ix,
                    "iy": iy,
                    "center_x": float(cell.centroid.x),
                    "center_y": float(cell.centroid.y),
                    "ownership_area_m2": float(ownership.area),
                    "roi_intersection_ratio": float(ownership.area / cell.area),
                    "geometry": ownership,
                    "processing_geometry": processing,
                }
            )

    if not records:
        raise ValueError(f"No valid ownership tiles for {region}")

    tiles = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
    tiles = tiles.sort_values(["ix", "iy"], kind="stable").reset_index(drop=True)
    tiles["tile_id"] = [f"{prefix}_{index:03d}" for index in range(1, len(tiles) + 1)]

    if dev_fraction > 0:
        tiles, split_details = _assign_band_split(tiles, region, dev_fraction)
    else:
        tiles["split"] = f"{region.lower()}_test"
        split_details = {"strategy": "all_test"}

    split_details.update(
        {
            "grid_anchor": [float(x0), float(y0)],
            "tile_size_m": TILE_SIZE_M,
            "context_margin_m": CONTEXT_MARGIN_M,
        }
    )
    return tiles, split_details


def _split_regions_from_tiles(tiles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """由 ownership tile 直接生成 split 区域，不依赖外部划分文件。"""
    split_regions = tiles[["region", "split", "geometry"]].dissolve(
        by=["region", "split"], as_index=False
    )
    split_regions["source"] = "generated_from_ownership_tiles"
    return split_regions[["split", "region", "source", "geometry"]]


def _status(geometry, roi):
    """完整建筑不做 ROI 边界裁断，仅通过代表点判断正式归属。"""
    if geometry.intersects(roi):
        return (
            "inside_roi"
            if roi.covers(geometry.representative_point())
            else "roi_boundary_context"
        )
    return "outside_roi"


def _clean_osm_master(source: Path, crs: str) -> gpd.GeoDataFrame:
    """Read OSM buildings (.osm/.pbf via the GDAL OSM driver, or any vector file)."""
    if source.suffix.lower() in (".osm", ".pbf"):
        frame = gpd.read_file(source, layer="multipolygons")
    else:
        frame = gpd.read_file(source)
    frame = frame.to_crs(crs)
    if "building" in frame:
        frame = frame.loc[
            frame.building.notna() & ~frame.building.isin(["no", "0", "false"])
        ].copy()
    if "osm_id" in frame and "osm_way_id" in frame:
        frame["source_osm_id"] = np.where(
            frame["osm_id"].notna(),
            "relation/" + frame["osm_id"].astype(str),
            "way/" + frame["osm_way_id"].astype(str),
        )
    else:
        frame["source_osm_id"] = [f"feature/{index}" for index in range(len(frame))]
    frame["geometry"] = [clean_geom(geometry) for geometry in frame.geometry]
    frame = frame.loc[frame.geometry.notna() & ~frame.geometry.is_empty].copy()
    frame["part_id"] = frame["source_osm_id"]
    frame["Elevation"] = np.nan
    return group_reference(frame[["part_id", "Elevation", "geometry"]])


def _assign_master_ids(
    frame: gpd.GeoDataFrame, prefix: str, uid_field: str, roi
) -> gpd.GeoDataFrame:
    """按规范化几何哈希分配稳定 UID，并记录对象与 ROI 的关系。"""
    frame = frame.copy()
    frame["_geom_hash"] = [
        hashlib.sha256(geometry.normalize().wkb).hexdigest()
        for geometry in frame.geometry
    ]
    frame = (
        frame.sort_values("_geom_hash", kind="stable")
        .drop_duplicates("_geom_hash")
        .reset_index(drop=True)
    )
    frame[uid_field] = [f"{prefix}_{index:06d}" for index in range(1, len(frame) + 1)]
    frame["building_id"] = frame[uid_field]
    frame["roi_status"] = [_status(geometry, roi) for geometry in frame.geometry]
    frame["in_roi"] = frame.roi_status.eq("inside_roi")
    frame["owner_tile_id"] = ""
    frame["is_owner"] = False
    return gpd.GeoDataFrame(
        frame.drop(columns="_geom_hash"), geometry="geometry", crs=frame.crs
    )


def _assign_owners(frame: gpd.GeoDataFrame, tiles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """根据代表点所在 ownership cell 为每个 ROI 内对象指定唯一 owner。"""
    frame = frame.copy()
    spatial_index = tiles.sindex
    owners = []

    for geometry, status in zip(frame.geometry, frame.roi_status):
        if status != "inside_roi":
            owners.append("")
            continue

        point = geometry.representative_point()
        candidate_indices = list(spatial_index.query(point, predicate="intersects"))
        candidates = tiles.iloc[candidate_indices] if candidate_indices else tiles.iloc[0:0]
        candidates = candidates.loc[candidates.geometry.apply(lambda cell: cell.covers(point))]  # noqa: B023

        if candidates.empty:
            raise ValueError("An in-ROI object could not be assigned to any ownership tile")

        # 代表点恰好落在网格边界时可能同时被多个 cell covers；用中心距离和
        # tile_id 作确定性消歧，保证每个对象只有一个 owner。
        if len(candidates) > 1:
            candidates = candidates.assign(
                _distance=(candidates.center_x - point.x) ** 2
                + (candidates.center_y - point.y) ** 2
            ).sort_values(["_distance", "tile_id"], kind="stable")

        owners.append(str(candidates.iloc[0].tile_id))

    frame["owner_tile_id"] = owners
    split_by_tile = tiles.set_index("tile_id")["split"].to_dict()
    frame["split"] = frame.owner_tile_id.map(split_by_tile).fillna("")
    frame["is_owner"] = frame.owner_tile_id.ne("")
    return frame


# -----------------------------------------------------------------------------
# RPC / DSM 栅格支持与 tile 物化
# -----------------------------------------------------------------------------


def sensor_polygon(ground, crs, rpc, heights):
    """计算多个高程假设下 RPC 投影足迹的保守公共区域。"""
    parts = (ground,) if ground.geom_type == "Polygon" else tuple(ground.geoms)
    versions = []

    for elevation in heights:
        polygons = []
        for part in parts:
            rings = []
            for ring in [part.exterior, *part.interiors]:
                count = max(4, int(np.ceil(ring.length / BOUNDARY_SAMPLE_M)))
                xy = np.asarray(
                    [
                        ring.interpolate(index * ring.length / count).coords[0]
                        for index in range(count)
                    ]
                )
                lon, lat = transform(crs, "EPSG:4326", xy[:, 0], xy[:, 1])
                pixels = rpc_pixels(
                    rpc,
                    np.column_stack(
                        [lon, lat, np.full(count, elevation, dtype=float)]
                    ),
                )
                if not np.isfinite(pixels).all():
                    raise ValueError("Nonfinite RPC projection")
                rings.append(pixels)

            polygon = Polygon(rings[0], rings[1:])
            if not polygon.is_valid:
                raise ValueError("Invalid RPC projected polygon")
            polygons.append(polygon)

        versions.append(unary_union(polygons))

    return intersection_all(versions).buffer(-SENSOR_GUARD_PX)


def _sample_rpc_rate(ground, crs, transformer, heights):
    points = []
    polygons = (ground,) if ground.geom_type == "Polygon" else tuple(ground.geoms)
    for polygon in polygons:
        for ring in [polygon.exterior, *polygon.interiors]:
            count = max(4, math.ceil(ring.length / BOUNDARY_SAMPLE_M))
            points.extend(
                ring.interpolate(index * ring.length / count).coords[0]
                for index in range(count)
            )

    if not points:
        return 0.0

    xy = np.asarray(points, dtype=float)
    lon, lat = transform(crs, "EPSG:4326", xy[:, 0], xy[:, 1])
    total = 0
    finite = 0
    for elevation in heights:
        pixels = rpc_pixels(
            transformer,
            np.column_stack(
                [lon, lat, np.full(len(xy), elevation, dtype=float)]
            ),
        )
        total += len(pixels)
        finite += int(np.isfinite(pixels).all(axis=1).sum())
    return float(finite / total) if total else 0.0


def _dsm_tile(ds, geometry, crs):
    """按 processing extent 读取 DSM，允许 ROI 边缘窗口越界并以 NaN 填充。"""
    target = gpd.GeoSeries([geometry], crs=crs).to_crs(ds.crs).iloc[0]
    raw = from_bounds(*target.bounds, transform=ds.transform)
    col0 = math.floor(raw.col_off)
    row0 = math.floor(raw.row_off)
    col1 = math.ceil(raw.col_off + raw.width)
    row1 = math.ceil(raw.row_off + raw.height)
    window = Window(col0, row0, col1 - col0, row1 - row0)

    values = (
        ds.read(1, window=window, boundless=True, masked=True)
        .astype("float32")
        .filled(np.nan)
    )
    return window, values, float(np.isfinite(values).mean())


def _image_tile(ds, ground, crs, rpc, bands, heights):
    """将 processing extent 通过 RPC 投影到影像空间并读取保守有效窗口。"""
    with RPCTransformer(rpc) as transformer:
        rpc_rate = _sample_rpc_rate(ground, crs, transformer, heights)
        support = sensor_polygon(ground, crs, transformer, heights)

    if support.is_empty:
        raise ValueError("RPC support is empty after sensor guard")

    x0, y0, x1, y1 = support.bounds
    x0, y0 = max(0, math.floor(x0)), max(0, math.floor(y0))
    x1, y1 = min(ds.width, math.ceil(x1)), min(ds.height, math.ceil(y1))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("RPC support does not intersect the image")

    window = Window(x0, y0, x1 - x0, y1 - y0)
    data = ds.read(bands, window=window, masked=True)
    support_mask = geometry_mask(
        [support],
        (int(window.height), int(window.width)),
        Affine.translation(window.col_off, window.row_off),
        invert=True,
    )
    valid = support_mask & ~np.ma.getmaskarray(data).any(axis=0)
    return (
        window,
        gray(data.filled(0)),
        valid,
        rpc_rate,
        int(support_mask.sum()),
    )


def _global_radiometry(ds, bands):
    """为同一区域所有 tile 计算统一的 2%--98% 辐射拉伸范围。"""
    sample = ds.read(
        bands,
        out_shape=(len(bands), min(2048, ds.height), min(2048, ds.width)),
        masked=True,
    )
    values = gray(sample.filled(0))[~np.ma.getmaskarray(sample).any(axis=0)]
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("Source image has no finite radiometry")

    if len(values) > MAX_RADIOMETRY_SAMPLES:
        values = values[
            np.linspace(0, len(values) - 1, MAX_RADIOMETRY_SAMPLES, dtype=int)
        ]
    lo, hi = np.percentile(values, [2, 98])
    if hi <= lo:
        raise ValueError("Source image has no radiometric contrast")
    return float(lo), float(hi)


def _tile_destination(output: Path, split: str, tile_id: str) -> Path:
    """返回 tile 的固定数据集目录。"""
    if split.endswith("_dev"):
        return output / "dev" / tile_id
    return output / "test" / split / tile_id


def _dataset_group(split: str) -> str:
    return "dev" if split.endswith("_dev") else "test"


def _processing_tiles(tiles: gpd.GeoDataFrame, crs: str) -> gpd.GeoDataFrame:
    """将 processing_geometry 转为当前活动几何列。"""
    return (
        tiles.drop(columns=["geometry"])
        .set_geometry("processing_geometry")
        .set_crs(crs, allow_override=True)
        .rename_geometry("geometry")
    )


def _intersecting_rows(
    frame: gpd.GeoDataFrame, spatial_index, geometry
) -> gpd.GeoDataFrame:
    """利用空间索引筛选相交对象，并保持原始行顺序。"""
    indices = sorted(spatial_index.query(geometry, predicate="intersects"))
    return frame.iloc[indices].copy()


def _write_image_tile(
    source, path: Path, window: Window, data: np.ndarray, valid: np.ndarray
):
    """写出单波段影像 tile，并同步平移 RPC 偏移量。"""
    profile = source.profile.copy()
    profile.update(
        driver="GTiff",
        count=1,
        dtype="uint8",
        nodata=None,
        width=int(window.width),
        height=int(window.height),
        transform=source.window_transform(window),
        compress="deflate",
    )
    profile.pop("photometric", None)

    with rasterio.open(path, "w", **profile) as target:
        target.write(data, 1)
        target.write_mask(valid.astype("uint8") * 255)
        rpc_tags = source.rpcs.to_gdal()
        rpc_tags["LINE_OFF"] = str(source.rpcs.line_off - window.row_off)
        rpc_tags["SAMP_OFF"] = str(source.rpcs.samp_off - window.col_off)
        target.update_tags(ns="RPC", **rpc_tags)


def _write_dsm_tile(source, path: Path, window: Window, values: np.ndarray):
    """写出 float32 DSM tile，并以有限值掩膜标记有效区域。"""
    profile = source.profile.copy()
    profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=np.nan,
        width=int(window.width),
        height=int(window.height),
        transform=source.window_transform(window),
        compress="deflate",
    )

    with rasterio.open(path, "w", **profile) as target:
        target.write(values.astype("float32"), 1)
        target.write_mask(np.isfinite(values).astype("uint8") * 255)


def _materialize_region(
    region: str,
    output: Path,
    roi_frame: gpd.GeoDataFrame,
    osm: gpd.GeoDataFrame,
    tiles: gpd.GeoDataFrame,
    split_regions: gpd.GeoDataFrame,
    config: dict,
):
    """裁切并写出每个 tile 的影像、DSM、矢量上下文与审计元数据。"""
    crs = config["crs"]
    image_path = Path(config["image"])
    dsm_path = Path(config["dsm"])
    region_dir = output / "regions" / region
    region_dir.mkdir(parents=True, exist_ok=True)

    _write_gpkg(roi_frame, region_dir / "roi.gpkg", "roi")
    _write_gpkg(osm, region_dir / "osm_master.gpkg", "osm_master")
    _write_gpkg(split_regions, region_dir / "split_regions.gpkg", "split_regions")

    processing_layer = _processing_tiles(tiles, crs)
    _write_gpkg(
        processing_layer,
        region_dir / "processing_tiles.gpkg",
        "processing_tiles",
    )
    _write_gpkg(
        tiles.drop(columns=["processing_geometry"]),
        region_dir / "ownership.gpkg",
        "ownership",
    )

    rows = []
    support_errors = []
    osm_index = osm.sindex

    with rasterio.open(image_path) as image, rasterio.open(dsm_path) as dsm:
        if image.rpcs is None:
            raise ValueError(f"RPC metadata is required: {image_path}")
        lo, hi = _global_radiometry(image, config["bands"])

        for tile in tiles.itertuples(index=False):
            tile_id = str(tile.tile_id)
            split = str(tile.split)
            dataset_group = _dataset_group(split)
            dest = _tile_destination(output, split, tile_id)
            dest.mkdir(parents=True, exist_ok=True)

            try:
                z_window, z_values, dsm_ratio = _dsm_tile(
                    dsm, tile.processing_geometry, crs
                )
                finite_z = z_values[np.isfinite(z_values)]
                if finite_z.size == 0:
                    raise ValueError("DSM has no finite support")

                heights = np.linspace(
                    float(finite_z.min()) - HEIGHT_MARGIN_M,
                    float(finite_z.max()) + HEIGHT_MARGIN_M,
                    5,
                )
                (
                    image_window,
                    image_data,
                    image_valid,
                    rpc_rate,
                    support_pixels,
                ) = _image_tile(
                    image,
                    tile.processing_geometry,
                    crs,
                    image.rpcs,
                    config["bands"],
                    heights,
                )
                image_valid_ratio = (
                    float(image_valid.sum() / support_pixels)
                    if support_pixels
                    else 0.0
                )

                stretched = (
                    np.clip((image_data - lo) / (hi - lo), 0, 1) * 255
                ).astype("uint8")
                stretched[~image_valid] = 0

                _write_image_tile(
                    image, dest / "image.tif", image_window, stretched, image_valid
                )
                _write_dsm_tile(dsm, dest / "dsm.tif", z_window, z_values)

                # tile 内保留 processing extent 相交的完整对象；正式汇总时只有
                # owner_tile_id == 当前 tile_id 的对象允许计数。
                local_osm = _intersecting_rows(
                    osm, osm_index, tile.processing_geometry
                )
                local_osm["is_owner"] = local_osm.owner_tile_id.astype(str).eq(tile_id)

                local_ownership = tiles.loc[tiles.tile_id.eq(tile_id)].drop(
                    columns=["processing_geometry"]
                )
                _write_gpkg(local_osm, dest / "osm.gpkg", "osm")
                _write_gpkg(
                    local_ownership,
                    dest / "ownership.gpkg",
                    "ownership",
                )
                _write_gpkg(
                    gpd.GeoDataFrame(
                        {
                            "tile_id": [tile_id],
                            "geometry": [tile.processing_geometry],
                        },
                        crs=crs,
                    ),
                    dest / "processing_extent.gpkg",
                    "processing_extent",
                )
                _write_gpkg(
                    gpd.GeoDataFrame(
                        {
                            "tile_id": [tile_id],
                            "split": [split],
                            "geometry": [tile.geometry],
                        },
                        crs=crs,
                    ),
                    dest / "coverage.gpkg",
                    "coverage",
                )

                tile_meta = {
                    "preprocessing_version": DATASET_VERSION,
                    "tile_id": tile_id,
                    "region": region,
                    "split": split,
                    "dataset_group": dataset_group,
                    "crs": crs,
                    "tile_center": [float(tile.center_x), float(tile.center_y)],
                    "ownership_bounds": list(map(float, tile.geometry.bounds)),
                    "processing_bounds": list(
                        map(float, tile.processing_geometry.bounds)
                    ),
                    "roi_intersection_area_m2": float(tile.ownership_area_m2),
                    "roi_intersection_ratio": float(tile.roi_intersection_ratio),
                    "context_margin_m": CONTEXT_MARGIN_M,
                    "tile_size_m": TILE_SIZE_M,
                    "dsm_valid_ratio": dsm_ratio,
                    "image_valid_ground_ratio": image_valid_ratio,
                    "image_window_size": [
                        int(image_window.width),
                        int(image_window.height),
                    ],
                    "rpc_finite_projection_rate": rpc_rate,
                    "source_image": image_path.name,
                    "source_dsm": dsm_path.name,
                    "source_bands": config["bands"],
                    "radiometry_percentiles": [2, 98],
                    "radiometry_values": [lo, hi],
                }
                (dest / "tile_metadata.json").write_text(
                    json.dumps(
                        tile_meta,
                        ensure_ascii=False,
                        indent=2,
                        allow_nan=False,
                    ),
                    encoding="utf8",
                )

                rows.append(
                    {
                        "tile_id": tile_id,
                        "region": region,
                        "dataset_group": dataset_group,
                        "dataset_path": dest.relative_to(output).as_posix(),
                        "source_image": image_path.name,
                        "source_dsm": dsm_path.name,
                        "source_bands": ",".join(map(str, config["bands"])),
                        "source_gsd": f"{abs(image.res[0])}x{abs(image.res[1])}",
                        "crs": crs,
                        "image_crs": str(image.crs),
                        "dsm_crs": str(dsm.crs),
                        "block_id": f"{region}_{tile.ix}_{tile.iy}",
                        "tile_size_m": TILE_SIZE_M,
                        "context_margin_m": CONTEXT_MARGIN_M,
                        "roi_intersection_area_m2": float(tile.ownership_area_m2),
                        "roi_intersection_ratio": float(tile.roi_intersection_ratio),
                        "center_x": float(tile.center_x),
                        "center_y": float(tile.center_y),
                        "processing_bounds": json.dumps(
                            list(map(float, tile.processing_geometry.bounds))
                        ),
                        "dsm_valid_ratio": dsm_ratio,
                        "image_valid_ground_ratio": image_valid_ratio,
                        "rpc_finite_projection_rate": rpc_rate,
                        "preprocessing_version": DATASET_VERSION,
                        "split": split,
                    }
                )
            except Exception as error:  # noqa: BLE001
                support_errors.append(
                    {
                        "tile_id": tile_id,
                        "region": region,
                        "split": split,
                        "status": "failed",
                        "reason": f"{type(error).__name__}: {error}",
                    }
                )

    if support_errors:
        pd.DataFrame(support_errors).to_csv(
            region_dir / "raster_support_failures.csv", index=False
        )
    return pd.DataFrame(rows), support_errors


# -----------------------------------------------------------------------------
# 审计信息与总入口
# -----------------------------------------------------------------------------


def build_dataset(output: Path, regions: list[dict]):
    """Build the tiled dataset; each region dict holds name, prefix, crs, image, dsm, osm, roi, bands, dev_fraction."""
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    root_ownership = []
    root_processing = []
    root_splits = []
    all_metadata = []
    all_failures = []
    region_manifest = {}

    for config in regions:
        region = config["name"]
        crs = config["crs"]
        roi_frame, roi = _read_roi(Path(config["roi"]), region, crs)
        # roi_frame为区域米制CRS
        tiles, split_details = _build_tiles(
            region, config["prefix"], crs, roi, float(config.get("dev_fraction", 0.0))
        )
        split_regions = _split_regions_from_tiles(tiles)
        osm = _assign_master_ids(
            _clean_osm_master(Path(config["osm"]), crs),
            f"{config['prefix'].upper()}_OSM",
            "osm_uid",
            roi,
        )
        osm = _assign_owners(osm, tiles)

        metadata, failures = _materialize_region(
            region,
            output,
            roi_frame,
            osm,
            tiles,
            split_regions,
            config,
        )
        all_metadata.append(metadata)
        all_failures.extend(failures)

        root_ownership.append(
            tiles[
                [
                    "region",
                    "tile_id",
                    "center_x",
                    "center_y",
                    "ownership_area_m2",
                    "roi_intersection_ratio",
                    "split",
                    "geometry",
                ]
            ].to_crs("EPSG:4326")
        )

        processing = _processing_tiles(tiles, crs)
        root_processing.append(
            processing[
                [
                    "region",
                    "tile_id",
                    "center_x",
                    "center_y",
                    "ownership_area_m2",
                    "roi_intersection_ratio",
                    "split",
                    "geometry",
                ]
            ].to_crs("EPSG:4326")
        )
        root_splits.append(split_regions.to_crs("EPSG:4326"))

        ownership_union = tiles.geometry.union_all()
        region_manifest[region] = {
            "crs": crs,
            "n_tiles": len(tiles),
            "split": split_details,
            "n_osm_master": len(osm),
            "n_osm_inside_roi": int(osm.in_roi.sum()),
            "n_osm_boundary_context": int(
                osm.roi_status.eq("roi_boundary_context").sum()
            ),
            "roi_area_m2": float(roi.area),
            "ownership_union_area_m2": float(ownership_union.area),
            "ownership_gap_area_m2": float(roi.difference(ownership_union).area),
            "ownership_overlap_area_m2": float(
                max(0.0, tiles.geometry.area.sum() - ownership_union.area)
            ),
        }

    metadata = pd.concat(all_metadata, ignore_index=True) if all_metadata else pd.DataFrame()
    metadata.to_csv(output / "metadata.csv", index=False)
    if all_failures:
        pd.DataFrame(all_failures).to_csv(
            output / "raster_support_failures.csv", index=False
        )

    _write_gpkg(
        gpd.GeoDataFrame(
            pd.concat(root_ownership, ignore_index=True),
            geometry="geometry",
            crs="EPSG:4326",
        ),
        output / "ownership.gpkg",
        "ownership",
    )
    _write_gpkg(
        gpd.GeoDataFrame(
            pd.concat(root_processing, ignore_index=True),
            geometry="geometry",
            crs="EPSG:4326",
        ),
        output / "processing_tiles.gpkg",
        "processing_tiles",
    )
    _write_gpkg(
        gpd.GeoDataFrame(
            pd.concat(root_splits, ignore_index=True),
            geometry="geometry",
            crs="EPSG:4326",
        ),
        output / "split_regions.gpkg",
        "split_regions",
    )

    manifest = {
        "dataset_version": DATASET_VERSION,
        "config": {
            "regions": [config["name"] for config in regions],
            "tile_size_m": TILE_SIZE_M,
            "context_margin_m": CONTEXT_MARGIN_M,
            "minimum_roi_intersection_m2": MIN_ROI_INTERSECTION_M2,
            "grid_anchor": "floor(ROI_min / tile_size) * tile_size",
            "ownership_policy": "representative_point_in_ownership_cell",
        },
        "regions": region_manifest,
        "raster_support_failures": len(all_failures),
        "formal_eligible": len(all_failures) == 0,
    }
    (output / "build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="Output dataset directory")
    parser.add_argument("--region", required=True, help="Region name, e.g. MyCity")
    parser.add_argument("--prefix", required=True, help="Tile ID prefix, e.g. mc (tiles become mc_001, ...)")
    parser.add_argument("--crs", required=True, help="Metric projected CRS, e.g. EPSG:32650")
    parser.add_argument("--image", required=True, help="Optical image with embedded RPC metadata")
    parser.add_argument("--dsm", required=True, help="DSM GeoTIFF")
    parser.add_argument("--osm", required=True, help="OSM buildings (.osm/.pbf or any vector file)")
    parser.add_argument("--roi", required=True, help="Single-polygon region of interest")
    parser.add_argument("--bands", type=int, nargs="+", default=[1], help="1-based image bands to use")
    parser.add_argument("--dev-fraction", type=float, default=0.0,
                        help="Optional contiguous dev split fraction (the paper used 0.20 for one region)")
    args = parser.parse_args()

    region = {"name": args.region, "prefix": args.prefix, "crs": args.crs, "image": args.image,
              "dsm": args.dsm, "osm": args.osm, "roi": args.roi, "bands": args.bands,
              "dev_fraction": args.dev_fraction}
    manifest = build_dataset(Path(args.output), [region])
    print(
        json.dumps(
            {
                "formal_eligible": manifest["formal_eligible"],
                "raster_support_failures": manifest["raster_support_failures"],
                "regions": {
                    name: info["n_tiles"]
                    for name, info in manifest["regions"].items()
                },
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
