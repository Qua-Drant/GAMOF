"""建筑屋顶绝对高程估计与跨阶段一致性回退"""

import numpy as np
from pandas.api.types import is_bool_dtype
from rasterio.errors import CRSError, RasterioError

from .raster import polygon_support, polygon_values


def _restore_attribute(frame, index, column, value, *, scalar=True):
    """Restore metadata across GPKG bool/text dtypes without truthy strings.

    Reused vectors can load an originally boolean attribute as StringDtype.
    Widen only a rejected assignment; never stringify a boolean or coerce an
    arbitrary text value using bool(text). Geometry failures remain errors.
    """
    geometry = column == frame.geometry.name
    if not geometry and is_bool_dtype(frame[column].dtype):
        def bool_token(item):
            if isinstance(item, str) and item.strip().lower() in {'true', 'false'}:
                return item.strip().lower() == 'true'
            return item
        value = bool_token(value) if scalar else np.asarray([bool_token(item) for item in value], dtype=object)

    def assign():
        if scalar:
            frame.at[index, column] = value
        else:
            frame.loc[index, column] = value

    try:
        assign()
    except TypeError:
        if geometry:
            raise
        frame[column] = frame[column].astype(object)
        assign()


def estimate_roofs(buildings, dsm, *, quantile, erosion_m, skip_unsupported=False,
                   diagnostics=None, stage='roof', cache=None, previous=None,
                   preserve_existing_on_support_failure=False,
                   preserve_all_on_support_failure=False):
    """
    对建筑足迹向内缓冲 erosion_m，提取内缩面内的 DSM 像元，
    取指定分位数作为 roof_z 绝对海拔。若内缩消失或无有效像元则视为不支持。
    """
    supported_idx, heights, restored_rows = [], [], {}
    previous_by_id = {}
    if previous is not None and 'building_id' in previous:
        previous_by_id = previous.set_index('building_id').to_dict('index')

    def preserve_existing(row, info):
        """Keep a valid existing geometry when only roof support is unavailable."""
        if not preserve_all_on_support_failure and (
            not preserve_existing_on_support_failure or str(getattr(row, 'source', '')) != 'OSM'
        ):
            return False
        prior = previous_by_id.get(row.building_id, {})
        geometry = prior.get('geometry') if preserve_all_on_support_failure else None
        previous_valid = geometry is not None and not geometry.is_empty and geometry.is_valid
        if not previous_valid:
            geometry = row.geometry
        if geometry is None or geometry.is_empty or not geometry.is_valid:
            return False
        if preserve_all_on_support_failure:
            restored_rows[row.Index] = prior if previous_valid else {'geometry': geometry}
        prior_z = prior.get('roof_z', getattr(row, 'roof_z', np.nan) if preserve_all_on_support_failure else np.nan)
        supported_idx.append(row.Index)
        heights.append(float(prior_z) if np.isfinite(prior_z) else np.nan)
        info['support_failure_policy'] = 'preserve_previous_valid_geometry'
        info['roof_fallback_status'] = 'refinement_skipped_support'
        return True

    for row in buildings.itertuples():
        geom = row.geometry
        if geom is None or geom.is_empty:
            info = {'building_id': row.building_id, 'stage': stage, 'reason': 'empty_geometry'}
            if preserve_existing(row, info):
                if diagnostics is not None:
                    diagnostics.append(info)
                continue
            if skip_unsupported:
                continue
            raise ValueError(f"{row.building_id}: empty roof geometry")

        # 缓存命中检测
        cache_key = (id(dsm), str(buildings.crs), quantile, erosion_m, geom.wkb,
                     diagnostics is not None) if cache is not None else None
        if cache is not None and cache_key in cache:
            height, prev_info = cache[cache_key]
            supported_idx.append(row.Index)
            heights.append(height)
            if diagnostics is not None:
                diagnostics.append({**prev_info, 'building_id': row.building_id, 'stage': stage})
            continue

        # 足迹内缩与诊断统计初始化
        inner = geom.buffer(-erosion_m) if erosion_m else geom
        info = {
            'building_id': row.building_id, 'stage': stage, 'area_m2': geom.area,
            'inner_area_m2': inner.area, 'erosion_m': erosion_m,
            'reason': 'supported', 'valid_samples': 0
        }
        if diagnostics is not None:
            diagnostics.append(info)

        if inner.is_empty:
            info['reason'] = 'erosion_removed_geometry'
            if preserve_existing(row, info):
                continue
            if skip_unsupported:
                continue
            raise ValueError(f"{row.building_id}: erosion removed all geometry; policy required")

        # DSM 像元采样与分位数计算
        # Only local support reads may fall back. A closed dataset or invalid
        # CRS is a setup error; parameter/quantile and programming errors stay
        # outside this exception boundary and retain their normal failures.
        if preserve_all_on_support_failure and getattr(dsm, 'closed', False):
            raise ValueError('Roof support dataset is closed')
        try:
            values = polygon_values(dsm, inner, source_crs=buildings.crs)
            if diagnostics is not None:
                info.update(polygon_support(dsm, inner, source_crs=buildings.crs))
        except CRSError:
            raise
        except (RasterioError, ValueError) as exc:
            if not preserve_all_on_support_failure:
                raise
            info.update(reason='roof_support_exception',
                        support_exception_type=type(exc).__name__,
                        support_exception_message=str(exc),
                        support_error=f'{type(exc).__name__}: {exc}')
            if preserve_existing(row, info):
                continue
            raise

        info['valid_samples'] = int(values.size)
        if not values.size:
            info['reason'] = 'no_valid_dsm_pixels'
            if preserve_existing(row, info):
                continue
            if skip_unsupported:
                continue
            raise ValueError(f"{row.building_id}: no valid roof support")

        h = float(np.quantile(values, quantile))
        supported_idx.append(row.Index)
        heights.append(h)

        if cache is not None:
            cache[cache_key] = (h, info.copy())

    if not heights and not skip_unsupported:
        raise ValueError("No buildings have valid DSM roof support")

    result = buildings.loc[supported_idx].assign(roof_z=heights)
    for index, fields in restored_rows.items():
        for key, value in fields.items():
            if key in result and key != 'roof_z':
                _restore_attribute(result, index, key, value)
        result.at[index, 'roof_support_status'] = 'preserved_support_unavailable'
    if preserve_all_on_support_failure:
        valid_ids = {row.building_id for row in buildings.itertuples()
                     if row.geometry is not None and not row.geometry.is_empty and row.geometry.is_valid}
        if not valid_ids <= set(result.building_id):
            raise RuntimeError('Native safety lost a valid identity during roof estimation')
    return result


def estimate_roofs_checked(buildings, dsm, *, previous=None, drop_threshold_m=2.0,
                           diagnostics=None, stage='roof', cache=None,
                           preserve_existing_on_support_failure=False,
                           preserve_all_on_support_failure=False, **kwargs):
    """
    估计屋顶高程，并针对相邻阶段高程异常下降（>= drop_threshold_m）的建筑执行矢量化回退。
    回退时将恢复前一阶段的 geometry、roof_z 及关联状态，避免误将地面错判为屋顶。
    """
    current = estimate_roofs(
        buildings, dsm, diagnostics=diagnostics, stage=stage, cache=cache,
        previous=previous,
        preserve_existing_on_support_failure=preserve_existing_on_support_failure,
        preserve_all_on_support_failure=preserve_all_on_support_failure,
        **kwargs
    )
    if previous is None or 'roof_z' not in previous or 'roof_z' not in current:
        return current, 0

    # 建立历史索引并查找共同建筑
    prior = previous.set_index('building_id')
    common_mask = current['building_id'].isin(prior.index)
    if not common_mask.any():
        return current, 0

    common_current = current[common_mask]
    common_ids = common_current['building_id']
    old_z = prior.loc[common_ids, 'roof_z'].to_numpy(dtype=float)
    new_z = common_current['roof_z'].to_numpy(dtype=float)

    # 向量化判定高程骤降掩码
    drop_mask = np.isfinite(old_z) & np.isfinite(new_z) & ((old_z - new_z) >= drop_threshold_m)
    if not drop_mask.any():
        return current, 0

    rollback_idx = common_current.index[drop_mask]
    rolled_ids = common_ids[drop_mask]
    current = current.copy()

    # 批量还原前一阶段的属性与几何
    restore_cols = [c for c in previous.columns if c != 'building_id' and c in current.columns]
    for col in restore_cols:
        _restore_attribute(current, rollback_idx, col, prior.loc[rolled_ids, col].to_numpy(), scalar=False)

    # 标记回退状态
    current.loc[rollback_idx, 'height_consistency_status'] = 'rolled_back_height_drop'
    if stage == 'registered_roofs' and 'registration_status' in current.columns:
        current.loc[rollback_idx, 'registration_status'] = 'height_rollback'
    elif stage == 'refined_roofs' and 'refinement_status' in current.columns:
        current.loc[rollback_idx, 'refinement_status'] = 'height_rollback'

    return current, len(rollback_idx)
