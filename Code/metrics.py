"""面积并集和可选屋顶高程评估"""

import numpy as np
# 导入几何并集运算
from shapely.ops import unary_union
# 导入米制 CRS 校验函数
from .geometry import metric_crs


def area_metrics(
    prediction,
    truth,
    *,
    crs,
    coverage=None,
    prediction_height_field=None,
    truth_height_field=None,
    id_field=None,
    _prepared=False,
):
    """在显式米制 CRS 下计算面积指标和可选屋顶高程误差

    返回可写入 JSON 的字典；面积单位 m²，零分母为 None（JSON null）
    无效要素报错，空要素集合允许；重复实例另计数，不重复累加面积
    ``coverage`` 用于排除真值未覆盖区域，必须是独立的评价范围矢量"""
    # 确认评价 CRS 使用米制投影坐标
    if not _prepared:
        metric_crs(crs)

    def prepare(frame, *, clip_to=None):
        """投影并校验评估要素，统计拓扑相等的重复实例，再返回几何并集"""
        # 输入评价表必须声明源 CRS
        if not _prepared and frame.crs is None:
            raise ValueError("Evaluation requires explicit source CRS")
        # 将评价数据转换到统一 CRS
        if not _prepared:
            frame = frame.to_crs(crs)
        # 配置覆盖范围时先复制表再裁剪几何
        if clip_to is not None:
            frame = frame.copy()
            def polygonal_intersection(geom):
                """保留裁剪后有面积的面，丢弃边界接触产生的线/点"""
                # 空几何无法执行裁剪
                if geom is None:
                    return None
                # 计算几何与评价范围的交集
                clipped = geom.intersection(clip_to)
                if clipped.is_empty:
                    return None
                # 保留面和多面结果
                if clipped.geom_type in ("Polygon", "MultiPolygon"):
                    return clipped
                # 从 GeometryCollection 中提取面部件
                if clipped.geom_type == "GeometryCollection":
                    polygons = [
                        part
                        for part in clipped.geoms
                        if part.geom_type in ("Polygon", "MultiPolygon")
                    ]
                    return unary_union(polygons) if polygons else None
                # 其他结果类型没有面积评价意义
                return None

            # 对所有要素执行面交集裁剪
            frame["geometry"] = frame.geometry.map(polygonal_intersection)
            # 删除裁剪后为空的要素
            frame = frame.loc[
                frame.geometry.map(lambda geom: geom is not None and not geom.is_empty)
            ].copy()
        # 验证每个评价几何有效且为面类型
        # 已准备的数据只在裁剪改变几何后重新检查
        for geom in frame.geometry if not _prepared or clip_to is not None else ():
            if (
                geom is None
                or geom.is_empty
                or not geom.is_valid
                or geom.geom_type not in ("Polygon", "MultiPolygon")
            ):
                raise ValueError(
                    "Invalid or empty feature in evaluation; no implicit repair"
                )
        # 收集几何并构建空间索引
        geoms = list(frame.geometry)
        index = frame.sindex
        # 每个重复实例只计一次；空间索引用于减少 equals 比较，不定义匹配规则
        duplicate_count = sum(
            any(j < i and g.equals(geoms[j]) for j in index.query(g))
            for i, g in enumerate(geoms)
        )
        # 返回裁剪后的表、并集和重复计数
        return frame, frame.geometry.union_all(), duplicate_count

    # 初始化评价范围并集
    coverage_union = None
    # 有评价范围时先验证 CRS 和几何
    if coverage is not None:
        if coverage.crs is None:
            raise ValueError("Evaluation coverage requires explicit source CRS")
        # 将评价范围转换到统一 CRS 并合并
        coverage_union = coverage.to_crs(crs).geometry.union_all()
        if coverage_union.is_empty or not coverage_union.is_valid:
            raise ValueError("Evaluation coverage must be a valid non-empty geometry")

    # 分别准备预测和真值几何
    pred_frame, pred, pred_duplicates = prepare(prediction, clip_to=coverage_union)
    truth_frame, ref, truth_duplicates = prepare(truth, clip_to=coverage_union)
    # 面积混淆量来自整个区域的并集，不是逐栋指标的平均
    # 计算预测和真值并集之间的 TP、FP 和 FN 面积
    tp = pred.intersection(ref).area
    fp = pred.difference(ref).area
    fn = ref.difference(pred).area
    # 定义零分母时返回空值的安全除法
    ratio = lambda n, d: float(n / d) if d else None
    # 组装面积评价结果
    result = dict(
        protocol="area_union_v2",
        crs=str(crs),
        units="m2",
        coverage_applied=coverage is not None,
        prediction_count=len(pred_frame),
        truth_count=len(truth_frame),
        prediction_duplicates=pred_duplicates,
        truth_duplicates=truth_duplicates,
        tp_area=tp,
        fp_area=fp,
        fn_area=fn,
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        iou=ratio(tp, tp + fp + fn),
    )

    # 只有三个高度字段都提供时才执行屋顶高程评价
    if any((prediction_height_field, truth_height_field, id_field)):
        if not all((prediction_height_field, truth_height_field, id_field)):
            raise ValueError(
                "Prediction/truth height fields and id field must be provided together"
            )
        # 检查高度字段和 ID 字段存在且 ID 唯一
        for frame, field in (
            (pred_frame, prediction_height_field),
            (truth_frame, truth_height_field),
        ):
            if field not in frame.columns:
                raise ValueError(f"Missing height field: {field}")
            if id_field not in frame.columns:
                raise ValueError(f"Missing ID field: {id_field}")
            if frame[id_field].duplicated().any():
                raise ValueError(f"Height evaluation requires unique IDs: {id_field}")
        # 按建筑 ID 建立预测和真值高程序列
        pred_heights = pred_frame.set_index(id_field)[prediction_height_field]
        truth_heights = truth_frame.set_index(id_field)[truth_height_field]
        # 只保留两侧共有的建筑 ID
        common = pred_heights.index.intersection(truth_heights.index)
        # 对共有建筑计算高程差
        differences = (
            pred_heights.loc[common].astype(float)
            - truth_heights.loc[common].astype(float)
        ).dropna()
        # 有有效差值时计算 MAE、RMSE 和偏差
        if len(differences):
            result.update(
                height_count=int(len(differences)),
                height_mae=float(np.abs(differences).mean()),
                height_rmse=float(np.sqrt(np.square(differences).mean())),
                height_bias=float(differences.mean()),
            )
        # 没有有效差值时显式写入空统计
        else:
            result.update(
                height_count=0,
                height_mae=None,
                height_rmse=None,
                height_bias=None,
            )
    # 返回面积和可选高度评价结果
    return result
