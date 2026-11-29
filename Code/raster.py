"""栅格与 RPC 坐标边界：显式转换 CRS，以 GDAL 角点坐标进行像元采样与视窗裁剪"""

import math

import numpy as np
from rasterio.errors import WindowError
from rasterio.features import geometry_mask, geometry_window
from rasterio.windows import Window
from shapely import Polygon, box

from .geometry import coordinate_transformer, project_geometry


def polygon_window(dataset, geometry, *, pad_x=0, pad_y=0):
    """
    计算几何要素对应的栅格像元窗口。
    轴对齐栅格使用坐标变换直接计算行列界限，非轴对齐栅格回退至 rasterio 通用计算。
    """
    if geometry.is_empty:
        raise WindowError('Empty geometry has no raster window')
    if not dataset.transform.is_rectilinear:
        return geometry_window(dataset, [geometry], pad_x=pad_x, pad_y=pad_y)

    xmin, ymin, xmax, ymax = geometry.bounds
    inv = ~dataset.transform
    c0, r0 = inv * (xmin, ymin)
    c1, r1 = inv * (xmax, ymax)

    left = math.floor(min(c0, c1) - pad_x)
    top = math.floor(min(r0, r1) - pad_y)
    right = math.ceil(max(c0, c1) + pad_x)
    bottom = math.ceil(max(r0, r1) + pad_y)

    win = Window(left, top, right - left, bottom - top).intersection(
        Window(0, 0, dataset.width, dataset.height)
    )
    if win.width <= 0 or win.height <= 0:
        raise WindowError('Geometry window does not intersect raster extent')
    return win


def sample_points(dataset, xy, *, source_crs):
    """
    对输入点集在指定栅格上进行近邻高程采样，返回与输入点一一对应的 1D 数组。
    xy 为 source_crs 下的 (N, 2) 坐标；超出范围、无效像元或 NoData 统一返回 NaN。
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    out = np.full(len(xy), np.nan)

    finite_mask = np.isfinite(xy).all(axis=1)
    ids = np.flatnonzero(finite_mask)
    if not len(ids):
        return out

    x, y = xy[ids].T
    if source_crs != dataset.crs:
        x, y = coordinate_transformer(source_crs, dataset.crs).transform(x, y)

    col, row = ~dataset.transform * (x, y)
    valid = (
        np.isfinite(col) & np.isfinite(row) &
        (col >= 0) & (col < dataset.width) &
        (row >= 0) & (row < dataset.height)
    )
    if not valid.any():
        return out

    # 向量化定位最小包围窗口，集中读取切片
    c = np.floor(col[valid]).astype(int)
    r = np.floor(row[valid]).astype(int)
    c0, r0 = c.min(), r.min()
    window = Window(c0, r0, c.max() - c0 + 1, r.max() - r0 + 1)

    data = dataset.read(1, window=window, masked=True).astype(float).filled(np.nan)
    values = data[r - r0, c - c0]
    out[ids[valid]] = np.where(np.isfinite(values), values, np.nan)
    return out


def polygon_values(dataset, geometry, *, source_crs):
    """返回要素内部相交像元值组成的 1D 数组，用于屋顶或地面高程统计分析"""
    shape = project_geometry(geometry, source_crs, dataset.crs)
    if shape.is_empty:
        return np.array([], dtype=float)

    try:
        window = polygon_window(dataset, shape)
    except WindowError:
        return np.array([], dtype=float)

    data = dataset.read(1, window=window, masked=True).astype(float).filled(np.nan)
    inside = geometry_mask(
        [shape], data.shape, dataset.window_transform(window), invert=True, all_touched=False
    )
    return data[inside & np.isfinite(data)]


def polygon_support(dataset, geometry, *, source_crs):
    """评估建筑在栅格内的面积覆盖比例，并统计有效高程及 NoData 像元数量"""
    projected = project_geometry(geometry, source_crs, dataset.crs)

    # 轴对齐栅格直接构建矩形包围盒，加速交集计算
    if dataset.transform.is_rectilinear:
        raster_poly = box(*dataset.bounds)
    else:
        corners = [(0, 0), (dataset.width, 0), (dataset.width, dataset.height), (0, dataset.height)]
        raster_poly = Polygon([dataset.transform * p for p in corners])

    overlap = projected.intersection(raster_poly).area
    info = {
        'inside_raster_area_fraction': float(overlap / projected.area) if projected.area else 0.0,
        'total_samples': 0,
        'nodata_samples': 0,
        'valid_fraction': 0.0,
    }

    try:
        window = polygon_window(dataset, projected)
    except WindowError:
        return info

    data = dataset.read(1, window=window, masked=True).astype(float).filled(np.nan)
    mask = geometry_mask([projected], data.shape, dataset.window_transform(window), invert=True)

    total = int(mask.sum())
    valid = int((mask & np.isfinite(data)).sum())
    info.update(
        total_samples=total,
        nodata_samples=total - valid,
        valid_fraction=valid / total if total else 0.0,
    )
    return info


def rpc_pixels(transformer, lon_lat_height):
    """
    将 WGS84 坐标 (lon, lat, height) 转为连续亚像素列/行坐标 (col, row)。
    使用恒等操作 (op=np.positive) 保留角点浮点精度，避免四舍五入。
    """
    points = np.asarray(lon_lat_height, dtype=float).reshape(-1, 3)
    result = np.full((len(points), 2), np.nan)
    valid = np.isfinite(points).all(axis=1)

    if valid.any():
        row, col = transformer.rowcol(*points[valid].T, op=np.positive)
        result[valid] = np.column_stack((col, row))
    return result