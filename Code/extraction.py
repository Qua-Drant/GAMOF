"""建筑补全与融合：Hann 窗滑窗推理拼接整景概率图，RPC 反投影矢量化并与已有建筑增量融合"""

import hashlib
import json
import time
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.errors import NotGeoreferencedWarning, TransformWarning
from rasterio.features import shapes
from rasterio.transform import Affine, RPCTransformer
from rasterio.windows import Window
from shapely import STRtree
from shapely.geometry import GeometryCollection, shape
from shapely.ops import transform
from shapely.validation import make_valid

from .geometry import project_geometry, validate_buildings, write_native_gpkg


def infer_probability(session, image, *, config, logger=None, pixel_window=None):
    """
    按滑窗在 ROI/整景上执行模型推理，并采用二维 Hann 窗加权融合成平滑概率图。
    单波段自动广播至 3 通道，支持 uint8 原生量化或分位数拉伸。
    """
    size = config["block_size"]
    x0, y0, roi_w, roi_h = (0, 0, image.width, image.height) if pixel_window is None else tuple(map(int, pixel_window))
    stride = int(size * (1 - config["overlap_ratio"]))

    pad = size // 2
    height, width = roi_h + 2 * pad, roi_w + 2 * pad

    total = np.zeros((height, width), dtype=np.float32)
    weights = np.zeros_like(total)
    hann = np.outer(np.hanning(size), np.hanning(size)).astype(np.float32)

    def _positions(length):
        return sorted({*range(0, length - size + 1, stride), length - size})

    mean = np.asarray(config["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(config["std"], dtype=np.float32).reshape(3, 1, 1)
    input_name = session.get_inputs()[0].name
    is_uint8 = image.dtypes[0] == "uint8"

    for y in _positions(height):
        for x in _positions(width):
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=NotGeoreferencedWarning)
                data = image.read(
                    config["bands"],
                    window=Window(x0 + x - pad, y0 + y - pad, size, size),
                    boundless=True, masked=True
                ).astype(float).filled(np.nan)

            stretched = np.zeros_like(data, dtype=np.float32)
            for i, band in enumerate(data):
                valid = np.isfinite(band)
                if not valid.any():
                    continue
                if is_uint8:
                    stretched[i] = np.nan_to_num(band)
                else:
                    lo, hi = np.percentile(band[valid], config["stretch_percentiles"])
                    if hi > lo:
                        stretched[i] = np.nan_to_num(np.clip((band - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)

            tensor = ((stretched - mean) / std)[None].astype(np.float32)
            output = session.run(None, {input_name: tensor})[0]

            expected_shape = (1, config["expected_channels"], size, size)
            if output.shape != expected_shape:
                raise ValueError(f"Output violates configured NCHW shape: {output.shape}")
            if not np.isfinite(output).all() or np.any(output < 0) or np.any(output > 1):
                raise ValueError("ONNX output violates configured probability contract")

            prob = output[0, config["foreground_channel"]]
            total[y:y + size, x:x + size] += prob * hann
            weights[y:y + size, x:x + size] += hann

    total = total[pad : pad + roi_h, pad : pad + roi_w]
    weights = weights[pad : pad + roi_h, pad : pad + roi_w]

    if np.any(weights <= 0):
        raise ValueError("Incomplete Hann support")

    probability = total / weights
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=NotGeoreferencedWarning)
        valid_mask = image.read_masks(config["bands"], window=Window(x0, y0, roi_w, roi_h)).all(axis=0)

    probability[~valid_mask] = np.nan
    return probability


def fuse_polygons(buildings, geometries, *, partition_overlap_enabled=False, partition_containment_min=.9, partition_area_ratio_max=.5, ownership_catalog=None,
                  region_roi=None, source_tile=None, candidate_metadata=None, candidate_audit=None):
    """
    将同一 CRS 下的深度学习补全面融合到现有建筑表中。
    使用 STRtree 空间索引加速重叠排查：与已有建筑正面积相交的面被剔除，仅允许接触相交；
    对新增面去重，并生成稳定的 SHA256 building_id。
    """
    if not geometries:
        return buildings.copy()
    if candidate_metadata is not None and len(candidate_metadata) != len(geometries):
        raise ValueError("Candidate geometry/provenance lengths differ")

    bldg_tree = STRtree(buildings.geometry.values)
    buildings = buildings.copy()
    rows = []
    accepted = []

    for candidate_index, geom in enumerate(geometries):
        metadata = {} if candidate_metadata is None else dict(candidate_metadata[candidate_index])
        candidate_uid = metadata.get("candidate_uid") or "DL_" + hashlib.sha256(geom.normalize().wkb).hexdigest()
        def record_fusion(reason, **extra):
            if candidate_audit is not None:
                candidate_audit.append({
                    "building_id": candidate_uid, "candidate_uid": candidate_uid,
                    "stage": "native_fusion", "reason": reason,
                    "native_instance_id": metadata.get("native_instance_id"),
                    "source_tile": source_tile, "geometry_wkb": geom.wkb_hex, **extra,
                })
        if geom.is_empty or not geom.is_valid or geom.geom_type not in ("Polygon", "MultiPolygon"):
            raise ValueError("Invalid DL geometry; no implicit repair")

        if any(geom.equals(g) for g in accepted):
            record_fusion("rejected_exact_duplicate")
            continue
        parent_ids = []
        # 空间索引查询潜在相交候选，过滤正面积重叠
        cand_indices = bldg_tree.query(geom, predicate="intersects")
        overlaps = [i for i in cand_indices if geom.intersection(buildings.geometry.iloc[i]).area > 0]
        if overlaps:
            from .fusion_policy import can_partition
            if not partition_overlap_enabled or not all(can_partition(geom, buildings.geometry.iloc[i], partition_containment_min, partition_area_ratio_max) for i in overlaps):
                record_fusion("rejected_existing_overlap", overlapping_building_ids=[str(buildings.building_id.iloc[i]) for i in overlaps])
                continue
            remainders = {i: buildings.geometry.iloc[i].difference(geom) for i in overlaps}
            if any(g.is_empty or not g.is_valid or g.geom_type not in ('Polygon','MultiPolygon') or g.area < 30 for g in remainders.values()):
                record_fusion("rejected_unsafe_partition")
                continue
            # Partition rather than stack duplicate predictions. Union coverage
            # is retained; subsequent ACM still applies its normal safety gates.
            for i,g in remainders.items():
                parent_index = buildings.index[i]
                parent_ids.append(str(buildings.at[parent_index, 'building_id']))
                old_cuts = buildings.at[parent_index, '_fusion_cuts'] if '_fusion_cuts' in buildings else None
                cuts = json.loads(old_cuts) if isinstance(old_cuts, str) and old_cuts else []
                cuts.append({'child_id': candidate_uid, 'geometry_wkb': buildings.geometry.iloc[i].intersection(geom).wkb_hex})
                buildings.at[parent_index, '_fusion_cuts'] = json.dumps(cuts)
                buildings.at[buildings.index[i], 'geometry'] = g
                if '_osm_original_wkb' in buildings:
                    buildings.at[buildings.index[i], '_osm_original_wkb'] = g.wkb_hex

        # 候选新面之间拓扑相等性检查
        if any(geom.equals(g) for g in accepted):
            continue

        owner_tile = None
        in_roi = False
        representative = geom.representative_point()
        if region_roi is not None:
            in_roi = bool(region_roi.covers(representative))
        if in_roi and ownership_catalog is not None and len(ownership_catalog):
            dx = ownership_catalog["center_x"].to_numpy(float) - representative.x
            dy = ownership_catalog["center_y"].to_numpy(float) - representative.y
            owner_tile = str(ownership_catalog.iloc[int(np.argmin(dx * dx + dy * dy))]["tile_id"])
        row = {**metadata, "building_id": candidate_uid, "source": "DL", "geometry": geom}
        if parent_ids:
            row['parent_osm_uids'] = json.dumps(parent_ids)
        if ownership_catalog is not None or region_roi is not None or source_tile is not None:
            row.update({
                "candidate_uid": candidate_uid,
                "source_tile": source_tile,
                "owner_tile_id": owner_tile,
                "is_owner": bool(owner_tile is not None and owner_tile == source_tile),
                "in_roi": in_roi,
                "processing_status": "vectorized",
            })
        rows.append(row)
        accepted.append(geom)
        record_fusion("accepted", owner_tile_id=owner_tile, in_roi=in_roi,
                      parent_osm_uids=parent_ids)

    if not rows:
        return buildings.copy()

    extra = gpd.GeoDataFrame(rows, crs=buildings.crs)
    combined = pd.concat([buildings, extra], ignore_index=True)
    return validate_buildings(gpd.GeoDataFrame(combined, crs=buildings.crs))


def mask_geometries(mask, image, dsm, *, target_crs, logger=None, pixel_offset=(0, 0)):
    """
    将像元二值掩膜矢量化，并借助 DSM 迭代通过 RPC 逆变换投影至 target_crs。
    DSM 覆盖范围不足时自动回退至全局中位数高程，确保边缘像元反投影不中断。
    """
    sample = dsm.read(
        1, out_shape=(1, min(64, dsm.height), min(64, dsm.width)), masked=True
    ).astype(float).filled(np.nan)
    finite = sample[np.isfinite(sample)]
    if not finite.size:
        raise ValueError("DSM contains no finite elevation for RPC inverse")
    fallback_h = float(np.median(finite))

    geoms = []
    warning_count = 0
    candidate_count = 0
    t0 = time.perf_counter()

    with RPCTransformer(
        image.rpcs, RPC_DEM=dsm.name, RPC_DEMINTERPOLATION="bilinear", RPC_DEM_APPLY_VDATUM_SHIFT=False
    ) as inv, RPCTransformer(image.rpcs, RPC_HEIGHT=fallback_h) as fb:

        def _inverse_pixel(x, y, z=None):
            lon, lat = inv.xy(y, x, offset="ul")
            valid = np.isfinite(lon) & np.isfinite(lat)
            if not np.all(valid):
                fb_lon, fb_lat = fb.xy(y, x, offset="ul")
                lon = np.where(valid, lon, fb_lon)
                lat = np.where(valid, lat, fb_lat)
            if not np.isfinite([lon, lat]).all():
                raise ValueError("DL RPC inverse failed; check image/DSM coverage and RPC metadata")
            return lon, lat

        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=NotGeoreferencedWarning)
            mask_shapes = list(shapes(
                mask.astype(np.uint8), mask=mask,
                transform=Affine.translation(*pixel_offset), connectivity=4
            ))

        for mapping, _ in mask_shapes:
            candidate_count += 1
            if logger is not None and candidate_count % 500 == 0:
                logger.info("DL mask inverse progress: %d candidates (%.1fs)",
                            candidate_count, time.perf_counter() - t0)

            poly_px = shape(mapping)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", TransformWarning)
                geo_poly = transform(_inverse_pixel, poly_px)
            warning_count += sum(issubclass(item.category, TransformWarning) for item in caught)

            projected = project_geometry(geo_poly, 4326, target_crs)
            repaired = make_valid(projected) if not projected.is_valid else projected

            # 扁平化展开多边形或几何集合
            parts = repaired.geoms if isinstance(repaired, GeometryCollection) else [repaired]
            for p in parts:
                if not p.is_empty and p.is_valid and p.geom_type in ("Polygon", "MultiPolygon"):
                    geoms.append(p)

    if logger is not None and warning_count:
        logger.warning("RPC TransformWarning occurred %d times during DL mask inverse", warning_count)
    if logger is not None:
        logger.info("DL mask inverse completed: %d candidates -> %d geometries (%.3fs)",
                    candidate_count, len(geoms), time.perf_counter() - t0)

    return geoms


def _load_or_infer_probability(image, *, config, model_path, logger, pixel_window, cache_path):
    """加载缓存的概率矩阵或初始化 ONNX Runtime 执行整景推理并写入缓存"""
    if cache_path is not None and Path(cache_path).is_file():
        prob = np.load(cache_path)
        if logger is not None:
            logger.info('DL probability cache hit: %s', cache_path)
        return prob

    import onnxruntime as ort
    t0 = time.perf_counter()

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()

    options = ort.SessionOptions()
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if config.get('preoptimized', False)
        else ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    options.log_severity_level = 3
    options.intra_op_num_threads = 1
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')

    for name, value in config.get('input_dimensions', {}).items():
        options.add_free_dimension_override_by_name(name, value)

    available = ort.get_available_providers()
    if config.get('preoptimized', False) and 'CUDAExecutionProvider' not in available:
        raise RuntimeError('The preoptimized CUDA model requires CUDAExecutionProvider')

    providers = [
        (p, {'cudnn_conv_algo_search': 'HEURISTIC'}) if p == 'CUDAExecutionProvider' else p
        for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available
    ]
    if not providers:
        raise RuntimeError(f"ONNX Runtime has no usable execution provider: {available}")

    session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
    if logger is not None:
        logger.info("ONNX Runtime providers: %s (setup %.3fs)", session.get_providers(), time.perf_counter() - t0)
        logger.info("DL probability inference started")

    t_inf = time.perf_counter()
    probability = infer_probability(session, image, config=config, logger=logger, pixel_window=pixel_window)
    if logger is not None:
        logger.info("DL probability inference completed (%.3fs)", time.perf_counter() - t_inf)

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, probability)
        if logger is not None:
            logger.info('DL probability cache saved: %s', cache_path)

    return probability


def extract_and_fuse(buildings, image, dsm, *, config, model_path,
                     logger=None, diagnostics=None, artifact_dir=None,
                     pixel_window=None, probability_cache=None,
                     visualization_dir=None, candidate_diagnostics=None,
                     ownership_catalog=None, region_roi=None, source_tile=None,
                     native_audit_dir=None):
    """串联深度学习推理、阈值二值化、RPC 反算、质量过滤与拓扑融合"""
    if config.get('backbone', 'rsbuilding_onnx') == 'sam3_native_cache':
        return _extract_native_and_fuse(
            buildings, image, dsm, config=config, logger=logger, diagnostics=diagnostics,
            artifact_dir=artifact_dir, native_audit_dir=native_audit_dir,
            candidate_diagnostics=candidate_diagnostics, ownership_catalog=ownership_catalog,
            region_roi=region_roi, source_tile=source_tile,
        )
    prob = _load_or_infer_probability(
        image, config=config, model_path=model_path, logger=logger,
        pixel_window=pixel_window, cache_path=probability_cache
    )
    mask = np.isfinite(prob) & (prob > config["threshold"])
    if config.get('split_necks_px', 0) > 0:
        from .instance_split import split_necks
        mask = split_necks(mask, int(config['split_necks_px']))

    if logger is not None:
        logger.info("DL mask inverse started")

    offset = (pixel_window[0], pixel_window[1]) if pixel_window else (0, 0)
    geoms = mask_geometries(mask, image, dsm, target_crs=buildings.crs, logger=logger, pixel_offset=offset)

    from .dl_quality import filter_candidates
    filtered = filter_candidates(
        geoms, buildings, dsm, config=config.get('quality_filter', {}), diagnostics=diagnostics,
        candidate_diagnostics=candidate_diagnostics
    )
    if logger is not None:
        logger.info('DL quality gate: raw=%d retained=%d', len(geoms), len(filtered))

    result = fuse_polygons(
        buildings, filtered,
        partition_overlap_enabled=config.get('quality_filter', {}).get('partition_overlap_enabled', False),
        partition_containment_min=config.get('quality_filter', {}).get('partition_containment_min', .9),
        partition_area_ratio_max=config.get('quality_filter', {}).get('partition_area_ratio_max', .5),
        ownership_catalog=ownership_catalog,
        region_roi=region_roi,
        source_tile=source_tile,
    )
    if diagnostics is not None:
        diagnostics.update(n_mask_candidates=len(geoms), n_completed_candidates=len(result) - len(buildings))

    if artifact_dir is not None:
        out_path = Path(artifact_dir)
        np.save(out_path / 'probability.npy', prob)
        gpd.GeoDataFrame(geometry=geoms, crs=buildings.crs).to_file(
            out_path / 'mask_candidates.gpkg', driver='GPKG', index=False
        )
        gpd.GeoDataFrame(geometry=filtered, crs=buildings.crs).to_file(
            out_path / 'mask_candidates_filtered.gpkg', driver='GPKG', index=False
        )

    if visualization_dir is not None:
        out_path = Path(visualization_dir) / 'dl_binary'
        out_path.mkdir(parents=True, exist_ok=True)
        x0, y0, width, height = (0, 0, image.width, image.height) if pixel_window is None else tuple(map(int, pixel_window))
        binary = np.where(np.isfinite(prob), mask, 255).astype(np.uint8)
        profile = image.profile.copy()
        profile.update(
            driver='GTiff', width=width, height=height, count=1, dtype='uint8',
            nodata=255, transform=image.window_transform(Window(x0, y0, width, height)),
            compress='lzw', BIGTIFF='IF_SAFER'
        )
        with rasterio.open(out_path / 'dl_binary.tif', 'w', **profile) as dst:
            dst.write(binary, 1)

    return result


def _extract_native_and_fuse(buildings, image, dsm, *, config, logger, diagnostics,
                             artifact_dir, native_audit_dir, candidate_diagnostics,
                             ownership_catalog, region_roi, source_tile):
    """Use the same locked, mapped instances as the standalone/fusion controls."""
    from .native_candidates import prepare_native_candidates, write_native_audit
    from .dl_quality import filter_candidates

    audit, provenance = [], None
    try:
        candidates, provenance = prepare_native_candidates(
            image, dsm, config=config, source_tile=source_tile,
            target_crs=buildings.crs, audit=audit,
        )
        geoms = list(candidates.geometry)
        metadata = [row.drop(labels=['geometry', 'building_id', 'source']).to_dict()
                    for _, row in candidates.iterrows()]
        quality_audit = []
        filtered = filter_candidates(
            geoms, buildings, dsm, config=config.get('quality_filter', {}),
            diagnostics=diagnostics, candidate_diagnostics=quality_audit,
        )
        accepted_indices = []
        for item in quality_audit:
            index = item['candidate_index']
            item.update({key: metadata[index][key] for key in (
                'candidate_uid', 'native_instance_id', 'native_score', 'source_tile', 'native_window_id')})
            item['building_id'] = metadata[index]['candidate_uid']
            item['raw_ground_geometry_wkb'] = geoms[index].wkb_hex
            audit.append(item)
            if item['reason'] in {'accepted', 'accepted_smoothed', 'quality_filter_disabled',
                                  'screening_disabled', 'screening_disabled_smoothed'}:
                accepted_indices.append(index)
        if len(filtered) != len(accepted_indices):
            raise ValueError('Quality gate did not preserve native candidate lineage')
        filtered_metadata = [metadata[i] for i in accepted_indices]
        for attrs, geometry in zip(filtered_metadata, filtered):
            attrs['native_quality_geometry_wkb'] = geometry.wkb_hex
        result = fuse_polygons(
            buildings, filtered,
            partition_overlap_enabled=config.get('quality_filter', {}).get('partition_overlap_enabled', False),
            partition_containment_min=config.get('quality_filter', {}).get('partition_containment_min', .9),
            partition_area_ratio_max=config.get('quality_filter', {}).get('partition_area_ratio_max', .5),
            ownership_catalog=ownership_catalog, region_roi=region_roi, source_tile=source_tile,
            candidate_metadata=filtered_metadata, candidate_audit=audit,
        )
        if diagnostics is not None:
            diagnostics.update(n_mask_candidates=len(geoms), n_native_instances=provenance['native_instance_count'],
                               n_native_supported=provenance['supported_instance_count'],
                               n_native_common_candidates=len(candidates),
                               native_cache_state=provenance['state'],
                               native_common_state=provenance['common_state'],
                               n_native_mapping_rejected=provenance['mapping']['rejected_candidate_count'],
                               n_native_coherent_roof_fallback=provenance['mapping']['coherent_roof_fallback_accepted_count'],
                               n_completed_candidates=len(result) - len(buildings))
        if artifact_dir is not None:
            path = Path(artifact_dir)
            path.mkdir(parents=True, exist_ok=True)
            write_native_gpkg(candidates, path / 'native_candidates.gpkg')
            accepted = candidates.iloc[accepted_indices].copy()
            accepted.geometry = filtered
            write_native_gpkg(accepted, path / 'native_candidates_filtered.gpkg')
        if logger is not None:
            logger.info('SAM3 native cache state=%s common_state=%s instances=%d common=%d quality=%d fused=%d',
                        provenance['state'], provenance['common_state'], provenance['native_instance_count'], len(candidates),
                        len(filtered), len(result) - len(buildings))
        return result
    except Exception as error:
        audit.append({'stage': 'native_extraction', 'reason': 'failed',
                      'error': f'{type(error).__name__}: {error}'})
        raise
    finally:
        if candidate_diagnostics is not None:
            candidate_diagnostics.extend(audit)
        if native_audit_dir is not None or artifact_dir is not None:
            write_native_audit(native_audit_dir or artifact_dir, audit, provenance)
