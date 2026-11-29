"""Raster and geometry helpers used only by dataset preprocessing."""

import numpy as np
from rasterio.windows import Window
from shapely.ops import unary_union


def gray(data):
    # 单波段直接转浮点灰度
    if len(data)==1: return data[0].astype(float)
    # 三波段使用 BT.601 权重转换灰度
    if len(data)==3: return np.einsum('i,ijk->jk',np.array([0.299,0.587,0.114]),data.astype(float))
    raise ValueError('Choose one grayscale band or explicit RGB triplet')


def rpc_pixels(transformer, lon_lat_height):
    """
    将 N*3 的 WGS84 经度/纬度/高程转换为 N*2 的影像列/行
    GDAL rowcol 使用恒等 op 保留小数角点坐标，内部已处理中心约定，
    这里不能再加减半像素。非有限输入对应 NaN 输出
    """
    # 将输入整理为 N x 3 的经度、纬度、高程数组
    points = np.asarray(lon_lat_height, dtype=float).reshape(-1, 3)
    # 初始化 N x 2 的列、行输出数组
    result = np.full((len(points), 2), np.nan)
    # 标记所有坐标均有限的点
    valid = np.isfinite(points).all(axis=1)
    # 仅转换有限输入点
    if valid.any():
        # 使用 GDAL rowcol 保留小数像元坐标
        row, col = transformer.rowcol(*points[valid].T, op=np.positive)
        # 将行列结果调整为列、行顺序
        result[valid] = np.column_stack((col, row))
    # 返回影像列、行坐标
    return result


def polygonal(g):
    '''从复合几何中递归提取面部件并合并'''
    # 已经是面或多面时直接返回
    if g is None or g.is_empty:
        return None
    if g.geom_type in ('Polygon', 'MultiPolygon'):
        return g
    polygons = []
    for part in getattr(g, 'geoms', []):
        if part.geom_type in ('Polygon', 'MultiPolygon', 'GeometryCollection'):
            surface = polygonal(part)
            if surface is not None:
                polygons.append(surface)
    return unary_union(polygons) if polygons else None


def orientation(g):
    '''为面矢量定向'''
    # 获取最小旋转矩形的边界坐标
    c=np.asarray(g.minimum_rotated_rectangle.exterior.coords)
    # 计算各边向量并选取最长边
    edge=np.diff(c,axis=0); e=edge[np.argmax(np.linalg.norm(edge,axis=1))]
    # 返回归一化到 0-90 度的主方向
    return float(np.degrees(np.arctan2(e[1],e[0]))%90)


def clipped_window(bounds, width, height):
    # 获取并裁剪窗口边界到栅格范围
    x0,y0,x1,y1=bounds
    x0,y0 = max(0,int(np.floor(x0))),max(0,int(np.floor(y0)))
    x1,y1 = min(width,int(np.ceil(x1))),min(height,int(np.ceil(y1)))
    # 拒绝完全位于栅格外的窗口
    if x1<=x0 or y1<=y0: raise ValueError('Holdout outside raster')
    # 返回 Rasterio 窗口对象
    return Window(x0,y0,x1-x0,y1-y0)

