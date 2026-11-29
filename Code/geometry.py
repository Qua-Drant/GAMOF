"""建筑几何与 CRS 工具：负责矢量数据读取、投影变换、拓扑校验与几何提取"""

from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from shapely import STRtree, area, intersection
from shapely.ops import transform


def exact_unique(frame):
    """保留首次出现的拓扑完全一致的几何对象"""
    geoms = frame.geometry.values
    index = frame.sindex
    keep = [
        i for i, geom in enumerate(geoms)
        if not any(prev < i and geom.equals(geoms[prev]) for prev in index.query(geom))
    ]
    return frame.iloc[keep].copy()


@lru_cache(maxsize=32)
def metric_crs(crs):
    """校验并返回米制投影 CRS；拒绝经纬度或英制单位，保证距离与面积计算正确"""
    crs_obj = CRS.from_user_input(crs)
    if not crs_obj.is_projected or any(a.unit_conversion_factor != 1 for a in crs_obj.axis_info[:2]):
        raise ValueError("A projected CRS with metre axes is required")
    return crs_obj


@lru_cache(maxsize=32)
def coordinate_transformer(source_crs, target_crs):
    """缓存并复用坐标系转换器，统一使用 x/y (经度/纬度) 顺序"""
    return Transformer.from_crs(source_crs, target_crs, always_xy=True)


def project_geometry(geometry, source_crs, target_crs):
    """将单个几何对象从 source_crs 投影至 target_crs"""
    if source_crs == target_crs:
        return geometry
    return transform(coordinate_transformer(source_crs, target_crs).transform, geometry)


def validate_buildings(buildings):
    """
    向量化校验建筑要素：检查必要字段、唯一 ID、显式 CRS 以及有效的二维有限面几何。
    高程必须存储在属性字段中，不接收 3D 几何，保留原始拓扑错误以便排查。
    """
    if buildings.crs is None:
        raise ValueError("Building CRS is missing")
    if not {"building_id", "source", "geometry"} <= set(buildings.columns):
        raise ValueError("Required fields: building_id, source, geometry")

    # 校验 ID：非空、非空白字符且唯一
    str_ids = buildings.building_id.astype(str).str.strip()
    if buildings.building_id.isna().any() or str_ids.eq("").any() or str_ids.duplicated().any():
        raise ValueError("building_id must be non-null and unique")

    geoms = buildings.geometry
    # 1. 检查几何类型：必须是非空 Polygon 或 MultiPolygon
    type_valid = geoms.notna() & ~geoms.is_empty & geoms.geom_type.isin(["Polygon", "MultiPolygon"])
    if not type_valid.all():
        bad_id = buildings.loc[~type_valid, "building_id"].iloc[0]
        raise ValueError(f"{bad_id}: expected nonempty Polygon/MultiPolygon")

    # 2. 检查几何合法性、维度 (无 Z) 及坐标有限性
    geom_valid = geoms.is_valid & ~geoms.has_z & np.isfinite(buildings.bounds.to_numpy()).all(axis=1)
    if not geom_valid.all():
        bad_id = buildings.loc[~geom_valid, "building_id"].iloc[0]
        raise ValueError(f"{bad_id}: expected valid finite 2D geometry; elevations belong in fields")

    return buildings


def write_native_gpkg(frame, path, *, layer="buildings", verify=True):
    """Persist mixed native object types without Polygon-to-Multi promotion.

    GeoPackage permits an Unknown geometry layer. Readback checks use the
    active geometry and stable IDs, not a provenance attribute from an earlier
    processing stage. This preserves the actual candidate geometry and keeps a
    single polygon a single polygon even alongside multipart instances.
    """
    frame.to_file(path, layer=layer, driver="GPKG", index=False, engine="pyogrio",
                  geometry_type="Unknown", promote_to_multi=False)
    if verify:
        restored = gpd.read_file(path, layer=layer, engine="pyogrio")
        if len(restored) != len(frame) or restored.crs != frame.crs:
            raise ValueError("Native GeoPackage roundtrip changed row count or CRS")
        if "building_id" in frame:
            if list(restored.building_id) != list(frame.building_id):
                raise ValueError("Native GeoPackage roundtrip changed stable candidate row order")
            expected = frame.set_index("building_id")[frame.geometry.name]
            actual = restored.set_index("building_id")[restored.geometry.name]
            if not expected.index.is_unique or not actual.index.is_unique or set(expected.index) != set(actual.index):
                raise ValueError("Native GeoPackage roundtrip changed stable object identities")
            pairs = ((expected.at[uid], actual.at[uid]) for uid in expected.index)
        else:
            pairs = zip(frame.geometry, restored.geometry)
        if any(left.geom_type != right.geom_type or left.wkb != right.wkb for left, right in pairs):
            raise ValueError("Native GeoPackage roundtrip changed geometry type or exact WKB")
    return Path(path)


def read_buildings(path, *, id_field, source, target_crs, layer=None):
    """
    读取建筑矢量文件并转换至目标米制 CRS，统一规范为 [building_id, source, geometry] 三列。
    支持常用矢量文件格式（Shapefile/GeoPackage）以及 OSM (.osm / .pbf) 数据。
    """
    path_obj = Path(path)
    if path_obj.suffix.lower() in (".osm", ".pbf"):
        frame = gpd.read_file(path, layer="multipolygons")
        if "building" not in frame:
            raise ValueError("OSM multipolygons layer has no building tags")
        frame = frame[frame.building.notna() & ~frame.building.isin(["no", "0", "false"])].copy()

        # 向量化生成稳定且不冲突的 OSM 标识（优先 relation，其次 way）
        rel_id = frame.get("osm_id")
        way_id = frame.get("osm_way_id")
        is_rel = rel_id.notna() if rel_id is not None else pd.Series(False, index=frame.index)
        is_way = way_id.notna() if way_id is not None else pd.Series(False, index=frame.index)

        if not (is_rel | is_way).all():
            raise ValueError("OSM feature has no stable ID")

        frame["building_id"] = np.where(is_rel, "relation/" + rel_id.astype(str), "way/" + way_id.astype(str))
        frame["source"] = "OSM"
    else:
        frame = gpd.read_file(path, layer=layer)
        field = id_field or "building_id"
        if field not in frame:
            raise ValueError(f"Building ID field is missing: {field}")
        frame["building_id"] = frame[field]
        if "source" not in frame:
            frame["source"] = source

    # 统一转换投影。v2 context layers carry ownership metadata through the
    # frozen algorithm; legacy callers still receive the same three core
    # columns because these optional fields are absent in Dataset/.
    optional = [
        field for field in (
            "reference_uid", "osm_uid", "owner_tile_id", "is_owner",
            "in_roi", "split", "roi_status", "candidate_uid", "source_tile",
            "processing_status",
        ) if field in frame.columns
    ]
    out = frame[["building_id", "source", "geometry", *optional]].to_crs(metric_crs(target_crs))
    return validate_buildings(out)


def polygon_parts(geometry):
    """按序返回几何的所有面部件；单个 Polygon 封装为单元素元组"""
    return (geometry,) if geometry.geom_type == "Polygon" else tuple(geometry.geoms)


def rings(geometry):
    """按序生成几何各部件的外环与内环（孔洞）LinearRing 对象"""
    for part in polygon_parts(geometry):
        yield part.exterior
        yield from part.interiors


def increased_overlap_pairs(reference, candidate, tolerance_m2=0.0):
    """使用空间索引检索在微调后重叠面积增加且超出容差的建筑对下标"""
    ref_arr = np.asarray(reference, dtype=object)
    cand_arr = np.asarray(candidate, dtype=object)
    if len(ref_arr) != len(cand_arr):
        raise ValueError("Reference and candidate geometry counts must match")
    if not len(cand_arr):
        return np.empty((2, 0), dtype=np.int64)

    left, right = STRtree(cand_arr).query(cand_arr, predicate="intersects")
    unique = left < right
    left, right = left[unique], right[unique]
    if not len(left):
        return np.empty((2, 0), dtype=np.int64)

    new_area = area(intersection(cand_arr[left], cand_arr[right]))
    pos = new_area > tolerance_m2
    left, right, new_area = left[pos], right[pos], new_area[pos]
    if not len(left):
        return np.empty((2, 0), dtype=np.int64)

    old_area = area(intersection(ref_arr[left], ref_arr[right]))
    grew = new_area > old_area + tolerance_m2
    return np.vstack((left[grew], right[grew])).astype(np.int64, copy=False)
