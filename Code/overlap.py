"""增量复用模块：复用当前运行中输入未发生改变的已计算阶段结果（ID、几何与高程完全一致）"""

import pandas as pd


def reuse_stage(buildings, cached_input, cached_output, compute):
    """
    复用特征完全一致（building_id, geometry.wkb, roof_z）的已计算结果，保持原输入顺序并保留剔除状态。
    仅对新增或变动的建筑（如 DL 补全融合建筑）调用 compute 进行增量计算。
    """
    if buildings.empty:
        return buildings.copy()

    # 提取预计算阶段的特征签名 (WKB, roof_z)
    known = {row.building_id: (row.geometry.wkb, row.roof_z) for row in cached_input.itertuples()}
    reused_ids = {
        row.building_id for row in buildings.itertuples()
        if known.get(row.building_id) == (row.geometry.wkb, row.roof_z)
    }

    # 划分待增量计算的建筑子集
    mask = buildings.building_id.isin(reused_ids)
    pending = buildings.loc[~mask]
    fresh = compute(pending) if not pending.empty else cached_output.iloc[:0].copy()

    # 若没有任何可复用项，直接返回全新计算结果
    if not reused_ids:
        return fresh

    # 提取复用的缓存结果，并映射回当前输入的索引以便对齐
    cached = cached_output.loc[cached_output.building_id.isin(reused_ids)].copy()
    id_to_index = dict(zip(buildings.building_id, buildings.index))
    cached.index = [id_to_index[b_id] for b_id in cached.building_id]

    # 合并缓存与新增结果，严格按照原始输入顺序排序（自然保留过滤阶段剔除的要素）
    combined = pd.concat([cached, fresh])
    valid_indices = buildings.index[buildings.index.isin(combined.index)]
    return combined.loc[valid_indices].copy()