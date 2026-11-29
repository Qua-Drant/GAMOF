"""实验流程：负责配置、阶段调用、导出及运行状态记录"""

import hashlib
import json
import logging
import shutil
import sys
import subprocess
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import RPCTransformer

from .alignment import align_buildings
from .experiment import experiment_settings, osm_subset
from .extraction import extract_and_fuse
from .geometry import exact_unique, metric_crs, read_buildings, validate_buildings, write_native_gpkg
from .overlap import reuse_stage
from .raster import rpc_pixels
from .reconstruction import estimate_roofs_checked
from .refinement import refine_buildings

try:
    from ._rpc_cpu import rpc_projector
except ImportError:
    rpc_projector = None

ROOT = Path(__file__).resolve().parents[1]


def _code_provenance():
    """Capture the repository revision without making execution depend on Git."""
    record = {'commit': None, 'dirty': None}
    try:
        commit = subprocess.run(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, check=False,
            capture_output=True, text=True,
        )
        record['commit'] = commit.stdout.strip() or None
        dirty = subprocess.run(
            ['git', 'status', '--porcelain'], cwd=ROOT, check=False,
            capture_output=True, text=True,
        )
        record['dirty'] = bool(dirty.stdout.strip())
    except OSError:
        pass
    return record


# =====================================================================
# 1. 配置管理与辅助工具
# =====================================================================

def probability_cache_path(config, inputs, pixel_window):
    """返回固定的深度学习推理缓存路径"""
    if config['dl'].get('backbone', 'rsbuilding_onnx') == 'sam3_native_cache':
        return None
    cache_dir = experiment_settings(config).get('dl_cache_dir')
    if not cache_dir:
        return None
    payload = {
        'image': str(Path(inputs['image']).resolve()),
        'dsm': str(Path(inputs['dsm']).resolve()),
        'model': str(Path(inputs['model']).resolve()),
        'image_config': config['image'],
        'dl': {k: v for k, v in config['dl'].items() if k != 'quality_filter'},
        'pixel_window': pixel_window,
    }
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return Path(cache_dir) / f'{experiment_settings(config)["tile_id"]}_{key}.npy'


def validate_config(config):
    """检查完整配置的键、必填项与数值约束"""

    keys = {
        "inputs": "image buildings dsm model id_field source layer",
        "image": "bands stretch_percentiles",
        "height": "roof",
        "alignment": "enabled coarse_offsets_m boundary_spacing_m interior_spacing_m dispersion gradient_weight height_weight step_m levels beam_width decay rotation_step_deg rotation_range_deg",
        "dl": "block_size overlap_ratio threshold bands mean std stretch_percentiles output_kind expected_channels foreground_channel",
        "acm": "enabled mu alpha_spf lambda_len dt epsilon finsler_weight max_iter iou_high iou_low padding_px gaussian_kernel gaussian_sigma gradient_scale spf_epsilon spf_power advection_gain",
        "export": "shp",
    }
    optional = {
        "inputs": {"roi"},
        "image": {"fixed_radiometry"},
        "height": {"consistency_drop_m", "preserve_existing_on_support_failure", "preserve_all_on_support_failure"},
        "alignment": {
            "use_consensus", "consensus_parameters", "workers", "backend",
            "adaptive_consensus_enabled",
            "safe_update_enabled", "safe_update_existing_only", "tau_update",
            "min_optical_support_ratio", "min_dsm_support_ratio",
            "confidence_enabled", "confidence_medium_gain", "confidence_high_gain",
            "confidence_medium_margin", "confidence_high_margin",
            "confidence_medium_max_translation_m", "confidence_medium_max_rotation_deg",
            "geometry_update_existing_only", "native_safety", "roof_ring_contrast",
        },
        "dl": {"enabled", "input_dimensions", "overlap_cpu", "preoptimized", "quality_filter", "split_necks_px", "backbone"},
        "acm": {
            "method", "drlse_alpha", "workers", "backend", "tile_size_m", "regularization_enabled",
            "regularization_tolerance_m", "regularization_angle_tolerance_deg",
            "regularization_max_vertex_shift_m", "regularization_max_area_change",
            "regularization_complexity_guard_enabled",
            "regularization_method",
            "neighbor_halo_m", "overlap_tolerance_m2", "guarded_refinement_enabled",
            "guarded_refinement_existing_only", "refinement_evidence_min_gain",
            "refinement_evidence_max_loss", "preserve_existing_on_rejection",
            "existing_support_fallback_enabled",
            "layered_osm_fallback_enabled",
            "deformation_enabled", "deformation_existing_only", "native_safety_enabled", "native_instance_alternatives",
            "native_alternative_geometry_policy",
        },
    }

    required_top = set(keys) | {"crs", "vertical_datum"}
    if not required_top <= set(config) or not set(config) <= (required_top | {"experiment", "evaluation", "visualize", "native_safety"}):
        raise TypeError("Unexpected or missing top-level configuration key")
    safety = config.get('native_safety', {})
    if not isinstance(safety, dict) or type(safety.get('enabled', False)) is not bool:
        raise ValueError('native_safety.enabled must be boolean')
    if safety.get('enabled') and config.get('dl', {}).get('backbone') != 'sam3_native_cache':
        raise ValueError('Native instance safety requires the SAM3 cache backbone')

    if 'visualize' in config and not isinstance(config['visualize'], bool):
        raise ValueError('visualize must be boolean')

    backbone = config.get('dl', {}).get('backbone', 'rsbuilding_onnx')
    if backbone not in {'rsbuilding_onnx', 'sam3_native_cache'}:
        raise ValueError('Unknown DL backbone')
    if backbone == 'sam3_native_cache':
        from .native_candidates import NATIVE_OPTIONS, NATIVE_OPTIONAL, validate_native_config
        # Legacy probability options may remain in an inherited configuration,
        # but native masks do not use thresholding, channel merging or Hann.
        legacy_dl = set(keys['dl'].split())
        keys['dl'] = 'backbone block_size bands output_kind ' + ' '.join(sorted(NATIVE_OPTIONS))
        optional['dl'] |= legacy_dl | NATIVE_OPTIONAL
        validate_native_config(config['dl'])

    for section, names in keys.items():
        val = config[section]
        if not isinstance(val, dict):
            raise TypeError(f"{section} must be a mapping")
        req_set = set(names.split())
        if not req_set <= set(val) or not set(val) <= (req_set | optional.get(section, set())):
            raise ValueError(f"{section}: expected keys {names}")

    from .dl_quality import quality_config
    quality_config(config['dl'].get('quality_filter', {}))

    experiment = config.get('experiment', {})
    if 'visualize' in experiment and not isinstance(experiment['visualize'], bool):
        raise ValueError('experiment.visualize must be boolean')

    # 几何与屋顶校验
    metric_crs(config['crs'])
    roof = config['height']['roof']
    if set(roof) != {"quantile", "erosion_m"}:
        raise ValueError("height.roof requires quantile and erosion_m")
    if not np.isfinite([roof['quantile'], roof['erosion_m']]).all() or not 0 <= roof['quantile'] <= 1 or roof['erosion_m'] < 0:
        raise ValueError('Invalid roof quantile or erosion')
    if config['height'].get('consistency_drop_m', 2.0) <= 0:
        raise ValueError('height.consistency_drop_m must be positive and finite')

    # 波段与拉伸分位数
    for sec in ('image', 'dl'):
        cfg = config[sec]
        if len(cfg['bands']) not in (1, 3) or any(not isinstance(b, int) or b < 1 for b in cfg['bands']):
            raise ValueError(f'{sec}.bands requires one or three positive band numbers')
        p = cfg.get('stretch_percentiles', [0, 100])
        if len(p) != 2 or not 0 <= p[0] < p[1] <= 100:
            raise ValueError(f'Invalid {sec} stretch percentiles')

    # 配准与 ACM 边界检查
    a = config['alignment']
    if 0 not in a['coarse_offsets_m'] or not np.isfinite(a['coarse_offsets_m']).all():
        raise ValueError('Explicit finite coarse offsets must include zero')
    if a["dispersion"] not in ("std", "variance"):
        raise ValueError("Only approved std/variance dispersion is supported")
    if not 0 < a.get('rotation_step_deg', 1) <= a.get('rotation_range_deg', 5) <= 15:
        raise ValueError('Require 0 < rotation_step_deg <= rotation_range_deg <= 15')
    if min(a['gradient_weight'], a['height_weight']) < 0 or (a['gradient_weight'] + a['height_weight']) <= 0:
        raise ValueError('At least one nonnegative energy weight must be positive')
    if not 0 < a['decay'] < 1 or any(a[k] <= 0 for k in ('step_m', 'boundary_spacing_m', 'interior_spacing_m')):
        raise ValueError('Invalid alignment spacing/decay')
    for key in (
        'tau_update', 'min_optical_support_ratio', 'min_dsm_support_ratio',
        'confidence_medium_gain', 'confidence_high_gain',
        'confidence_medium_margin', 'confidence_high_margin',
        'confidence_medium_max_translation_m', 'confidence_medium_max_rotation_deg',
    ):
        if key in a and (isinstance(a[key], bool) or not np.isfinite(a[key]) or a[key] < 0):
            raise ValueError(f'Invalid alignment safety option: {key}')
    for key in ('safe_update_enabled', 'safe_update_existing_only', 'confidence_enabled',
                'adaptive_consensus_enabled', 'geometry_update_existing_only'):
        if key in a and type(a[key]) is not bool:
            raise ValueError(f'{key} must be boolean')
    if 'min_optical_support_ratio' in a and a['min_optical_support_ratio'] > 1:
        raise ValueError('min_optical_support_ratio must be in [0, 1]')
    if 'min_dsm_support_ratio' in a and a['min_dsm_support_ratio'] > 1:
        raise ValueError('min_dsm_support_ratio must be in [0, 1]')

    # DL 推理参数检查
    dl = config["dl"]
    size = dl['block_size']
    if backbone == 'rsbuilding_onnx':
        if size < 3 or not 0 < dl['overlap_ratio'] < 1 or not 0 < int(size * (1 - dl['overlap_ratio'])) < size:
            raise ValueError('Hann inference needs block >=3 and a valid overlap stride')
        if dl["output_kind"] != "probabilities" or not 0 <= dl["foreground_channel"] < dl["expected_channels"]:
            raise ValueError("Invalid DL channel or output kind")
    elif type(size) is not int or size < 1:
        raise ValueError('Native block_size must be a positive integer')

    # ACM 参数检查
    if config["acm"]["enabled"]:
        acm = config["acm"]
        if not 0 <= acm["iou_low"] <= acm["iou_high"] <= 1:
            raise ValueError("Invalid ACM IoU thresholds")
        if acm["max_iter"] < 1 or acm["gaussian_kernel"] < 1 or acm["gaussian_kernel"] % 2 != 1:
            raise ValueError("Invalid ACM iteration count or Gaussian kernel")
        for key in ("refinement_evidence_min_gain", "refinement_evidence_max_loss"):
            if key in acm and (isinstance(acm[key], bool) or not np.isfinite(acm[key]) or acm[key] < 0):
                raise ValueError(f"Invalid ACM safety option: {key}")
        for key in ("guarded_refinement_enabled", "guarded_refinement_existing_only", "preserve_existing_on_rejection",
                    "deformation_enabled", "deformation_existing_only"):
            if key in acm and type(acm[key]) is not bool:
                raise ValueError(f"{key} must be boolean")

    from .evaluation import settings
    settings(config.get('evaluation'))
    return config


def load_config(path):
    """读取 YAML/JSON，支持继承及 GAMOF 方法说明到执行参数的映射。"""
    import yaml

    def _merge(dst, src):
        for key, value in src.items():
            if isinstance(value, dict) and isinstance(dst.get(key), dict):
                _merge(dst[key], value)
            else:
                dst[key] = value

    def _method_config(document):
        """Use the editable method table, filling omitted fields from M1."""
        if document.get('method_status') == 'RETIRED_RSBUILDING_GAMOF':
            raise ValueError('RSBuilding GAMOF is retired. Use the 29-tile SAM3 development_v2 protocol; formal execution awaits Phase 3 approval.')
        defaults = document['source_config']
        base = _read(ROOT / defaults['pipeline_config'])
        method = document['pipeline_config']
        direct = {'crs', 'vertical_datum', 'visualize', 'image', 'height',
                  'dl', 'export', 'experiment', 'evaluation'}
        groups = direct | {'registration', 'confidence', 'consensus',
                           'refinement', 'completion'}
        if set(method) - groups:
            raise ValueError(f"Unknown GAMOF method sections: {set(method) - groups}")
        _merge(base, {key: value for key, value in method.items() if key in direct})
        _merge(base['alignment'], method.get('registration', {}))
        base['alignment'].update({f'confidence_{key}': value
                                  for key, value in method.get('confidence', {}).items()})
        consensus = method.get('consensus', {})
        if 'enabled' in consensus:
            base['alignment']['use_consensus'] = consensus['enabled']
        _merge(base['alignment']['consensus_parameters'],
               {key: value for key, value in consensus.items() if key != 'enabled'})
        refinement = {
            'enabled': 'guarded_refinement_enabled',
            'existing_only': 'guarded_refinement_existing_only',
            'evidence_min_gain': 'refinement_evidence_min_gain',
            'evidence_max_loss': 'refinement_evidence_max_loss',
            'preserve_existing_on_rejection': 'preserve_existing_on_rejection',
            'existing_support_fallback_enabled': 'existing_support_fallback_enabled',
        }
        refinement_values = method.get('refinement', {})
        if set(refinement_values) - (set(refinement) | {'fallback_geometry'}):
            raise ValueError('Unknown GAMOF refinement setting')
        if ('fallback_geometry' in refinement_values
                and refinement_values['fallback_geometry'] != 'fallback_previous_geometry'):
            raise ValueError('Only the existing fallback_previous_geometry policy is implemented')
        base['acm'].update({target: refinement_values[source]
                            for source, target in refinement.items() if source in refinement_values})
        completion = method.get('completion', {})
        mirrored = 'guarded_refinement_existing_only'
        if (mirrored in completion and 'existing_only' in refinement_values
                and completion[mirrored] != refinement_values['existing_only']):
            raise ValueError('GAMOF refinement.existing_only and completion.guarded_refinement_existing_only must agree')
        if mirrored in completion:
            base['acm'][mirrored] = completion[mirrored]
        quality = {key: value for key, value in completion.items()
                   if key not in {'quality_filter_enabled', mirrored, 'unchanged_from_frozen_v1'}}
        if 'quality_filter_enabled' in completion:
            quality['enabled'] = completion['quality_filter_enabled']
        _merge(base['dl']['quality_filter'], quality)

        # The frozen JSON supplies scientific defaults, not its old tile paths
        # or experiment identity. dataset_tile binds the selected current tile.
        base['inputs'] = {key: base['inputs'][key] for key in ('id_field', 'source', 'layer')}
        base['inputs'].update(image=None, buildings=None, dsm=None, roi=None,
                              model=str((ROOT / defaults['model']).resolve()))
        base['dl']['backbone'] = 'rsbuilding_onnx'
        base['experiment'].update(dataset_root=str((ROOT / document['dataset']['root']).resolve()),
                                  tile_id=None, region='')
        base['experiment'].pop('dataset_group', None)
        return base

    def _read(curr):
        curr = Path(curr)
        text = curr.read_text(encoding='utf8')
        raw = json.loads(text) if curr.suffix.lower() == '.json' else yaml.safe_load(text)
        if not isinstance(raw, dict):
            raise TypeError('YAML must contain a mapping')
        if raw.get('schema') == 'GAMOF_freeze':
            return _method_config(raw)

        parent = raw.pop('extends', None)
        base = _read(curr.parent / parent) if parent else {}

        # 相对路径转绝对路径
        for k, v in raw.get('inputs', {}).items():
            if k in ('image', 'buildings', 'dsm', 'model', 'roi') and v is not None:
                raw['inputs'][k] = str((curr.parent / v).resolve())
        if raw.get('experiment', {}).get('dataset_root'):
            raw['experiment']['dataset_root'] = str((curr.parent / raw['experiment']['dataset_root']).resolve())
        if raw.get('dl', {}).get('native_cache'):
            raw['dl']['native_cache'] = str((curr.parent / raw['dl']['native_cache']).resolve())
        if raw.get('dl', {}).get('native_candidate_whitelist'):
            raw['dl']['native_candidate_whitelist'] = str((curr.parent / raw['dl']['native_candidate_whitelist']).resolve())

        _merge(base, raw)
        return base

    return validate_config(_read(path))


def image_gradient(dataset, config):
    """按配置提取影像单波段/RGB，归一化 Sobel 梯度幅值 (0-255)，NoData 标为 NaN"""
    import cv2

    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=NotGeoreferencedWarning)
        bands = dataset.read(config["bands"], masked=True).astype(float).filled(np.nan)

    valid = np.isfinite(bands).all(axis=0)
    stretched = np.zeros_like(bands, dtype=np.uint8)

    for i, band in enumerate(bands):
        lo, hi = (0, 255) if config.get('fixed_radiometry', False) else np.percentile(band[valid], config["stretch_percentiles"])
        if hi > lo:
            stretched[i] = np.nan_to_num(np.clip((band - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)

    if len(bands) == 1:
        gray = stretched[0]
    elif len(bands) == 3:
        gray = cv2.cvtColor(np.moveaxis(stretched, 0, -1), cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError("Choose one grayscale band or three explicit RGB bands")

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)

    if config.get('fixed_radiometry', False):
        grad = np.clip(mag / (4 * np.sqrt(2)), 0, 255)
    else:
        grad = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U).astype(float)

    valid_mask = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    grad[~valid_mask] = np.nan
    return grad


# =====================================================================
# 2. 状态追踪器与环境准备
# =====================================================================

class PipelineTracker:
    """管理实验流水线阶段状态、耗时统计与落盘输出"""

    def __init__(self, output_dir, experiment_cfg, logger, *, native_audit=False):
        self.output = output_dir
        self.exp = experiment_cfg
        self.logger = logger
        self.timings = []
        self.failures = []
        self.counts = {}
        self.active_stage = None
        self.active_stage_started = None
        self.pipeline_started = time.perf_counter()
        self.native_audit = native_audit

    def start(self, name):
        self.active_stage = name
        self.active_stage_started = time.perf_counter()
        self.logger.info("[STAGE:%s] START", name)

    def finish(self, name, frame, previous=None):
        now = time.perf_counter()
        seconds = now - (self.active_stage_started or self.pipeline_started)
        self.timings.append({
            'experiment_id': self.exp['experiment_id'], 'region': self.exp['region'],
            'tile_id': 'scene', 'stage': name, 'seconds': seconds, 'count': len(frame)
        })
        self.logger.info("[STAGE:%s] DONE seconds=%.3f count=%d", name, seconds, len(frame))

        if previous is not None:
            dropped = set(previous.building_id) - set(frame.building_id)
            for bid in dropped:
                self.failures.append({'building_id': bid, 'stage': name, 'reason': 'unsupported_or_filtered'})

        if self.native_audit:
            from .native_candidates import json_finite
            # Both OSM and native IDs survive in this loss/geometry audit.
            with (self.output / 'source_stage_lineage.jsonl').open('a', encoding='utf8') as stream:
                for _, row in frame.iterrows():
                    item = {'stage': name, 'building_id': str(row.building_id),
                            'source': str(row.source), 'state': 'retained',
                            'geometry_wkb': row.geometry.wkb_hex}
                    for field in ('candidate_uid', 'native_instance_id', 'native_window_id',
                                  'native_ground_geometry_wkb', 'native_quality_geometry_wkb',
                                  'registration_status', 'consensus_status', 'refinement_status',
                                  'owner_tile_id', 'source_tile'):
                        if field in row:
                            item[field] = row[field]
                    stream.write(json.dumps(json_finite(item), ensure_ascii=False, allow_nan=False) + '\n')
                if previous is not None:
                    for _, row in previous.loc[previous.building_id.isin(dropped)].iterrows():
                        stream.write(json.dumps({'stage': name, 'building_id': str(row.building_id),
                                                 'source': str(row.source), 'state': 'dropped',
                                                 'reason': 'unsupported_or_filtered',
                                                 'previous_geometry_wkb': row.geometry.wkb_hex}, ensure_ascii=False) + '\n')

        if self.exp['save_intermediates']:
            if self.native_audit:
                write_native_gpkg(frame, self.output / 'stages.gpkg', layer=name)
            else:
                frame.to_file(self.output / 'stages.gpkg', layer=name, driver='GPKG', index=False)

        self.active_stage = None
        self.active_stage_started = None

    def export_reports(self, support_reports, diagnostics=None):
        if self.exp['save_intermediates']:
            pd.DataFrame([self.counts]).to_csv(self.output / 'stage_counts.csv', index=False)
        pd.DataFrame(self.failures, columns=['building_id', 'stage', 'reason']).to_csv(
            self.output / 'processing_failures.csv', index=False
        )
        pd.DataFrame(self.timings).to_csv(self.output / 'runtime.csv', index=False)

        if support_reports:
            rep = pd.DataFrame(support_reports)
            rep.to_csv(self.output / 'dsm_support.csv', index=False)
            rep.groupby(['stage', 'reason'], dropna=False).size().rename('count').reset_index().to_csv(
                self.output / 'dsm_support_summary.csv', index=False
            )
        if diagnostics:
            pd.DataFrame(diagnostics).to_csv(self.output / 'diagnostics.csv', index=False)


def _prepare_output_dir(output, config):
    """Create an independent result version without deleting previous evidence."""
    from .experiment import require_output_path
    output = require_output_path(output, allow_scratch=True, inputs=[value for key, value in config.get('inputs', {}).items()
        if key in {'image', 'dsm', 'buildings', 'model', 'roi'} and value])
    output.mkdir(parents=True, exist_ok=False)
    return output


@contextmanager
def _setup_logging(output):
    """Show runtime progress without creating an additional log file."""
    logger = logging.getLogger(f"building_align.{output}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(levelname)s %(message)s"))

    logger.addHandler(ch)
    try:
        yield logger
    finally:
        for handler in (ch,):
            handler.flush()
            handler.close()
            logger.removeHandler(handler)


VISUALIZATION_STAGES = {
    'fused_unregistered': 'fusion_unregistered',
    'registered': 'registered',
    'acm_raw': 'acm_raw',
}


def _prepare_visualization_dir(output, enabled):
    """Create the optional, stage-separated visualization output tree."""
    if not enabled:
        return None
    root = Path(output) / 'visualization'
    for name in ('dl_binary', *VISUALIZATION_STAGES.values()):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def _save_visualization_vectors(frame, visualization_dir, stage, *, native_mode=False):
    if visualization_dir is None:
        return
    path = Path(visualization_dir) / VISUALIZATION_STAGES[stage] / 'buildings.gpkg'
    if native_mode:
        write_native_gpkg(frame, path)
    else:
        frame.to_file(path, layer='buildings', driver='GPKG', index=False)


# =====================================================================
# 3. 核心执行流程
# =====================================================================

def preserve_native_stage(previous, current, *, stage, diagnostics, overlap_tolerance_m2=0.0):
    """Preserve append identities and native geometry; reject new OSM collisions.

    This data-only backstop never accesses reference labels. Each restoration
    records a reason instead of silently discarding an unsupported identity.
    """
    import geopandas as gpd
    old = previous.set_index('building_id', drop=False)
    if current.building_id.duplicated().any():
        raise ValueError(f'{stage}: repeated building identity')
    if set(current.building_id) - set(old.index):
        raise ValueError(f'{stage}: unexpected identity after initialization')
    result = current.copy()
    missing = set(old.index) - set(result.building_id)
    if missing:
        result = gpd.GeoDataFrame(pd.concat([result, old.loc[sorted(missing)]], ignore_index=True),
                                  geometry='geometry', crs=previous.crs)
        diagnostics.extend({'building_id': str(uid), 'stage': stage,
                            'reason': 'identity_backstop_restored_previous'} for uid in sorted(missing))
    result = result.reset_index(drop=True)

    def restore_row(index, before):
        for field in result.columns.intersection(before.index):
            try:
                result.at[index, field] = before[field]
            except TypeError:
                # GeoPackage may encode a mixed nullable flag as text while a
                # tile column is bool. Preserve the original scalar without
                # asking pandas to reinterpret it or changing any geometry.
                if field == result.geometry.name:
                    raise
                result[field] = result[field].astype(object)
                result.at[index, field] = before[field]

    for index, row in result.iterrows():
        before = old.loc[row.building_id]
        valid = row.geometry is not None and not row.geometry.is_empty and row.geometry.is_valid
        reason = None
        if not valid:
            reason = 'invalid_proposal_restored_previous'
        elif str(row.source) == 'DL' and row.geometry.wkb_hex != before.geometry.wkb_hex:
            reason = 'native_geometry_backstop_restored_previous'
        if reason:
            restore_row(index, before)
            diagnostics.append({'building_id': str(row.building_id), 'stage': stage, 'reason': reason})
    changed = True
    while changed:
        changed = False
        for index in result.index:
            row = result.loc[index]
            before = old.loc[row.building_id]
            if str(row.source) != 'OSM' or row.geometry.equals(before.geometry):
                continue
            conflicts = []
            for other_index in result.sindex.query(row.geometry, predicate='intersects'):
                if other_index == index:
                    continue
                neighbour = result.iloc[other_index]
                old_neighbour = old.loc[neighbour.building_id]
                added = row.geometry.intersection(neighbour.geometry).area - before.geometry.intersection(old_neighbour.geometry).area
                if added > overlap_tolerance_m2:
                    conflicts.append(str(neighbour.building_id))
            if conflicts:
                restore_row(index, before)
                changed = True
                diagnostics.append({'building_id': str(row.building_id), 'stage': stage,
                                    'reason': 'new_neighbor_collision_restored_previous',
                                    'conflicting_ids': conflicts})
    if set(result.building_id) != set(previous.building_id):
        raise AssertionError(f'{stage}: identity preservation failed')
    return result


def run(config, output, *, scope=None):
    """执行完整实验：OSM载入 -> DL补全融合 -> 配准 -> ACM细化 -> 导出"""
    experiment = experiment_settings(config)
    np.random.seed(experiment['seed'])
    native_mode = config['dl'].get('backbone', 'rsbuilding_onnx') == 'sam3_native_cache'
    native_safety = bool(config.get('native_safety', {}).get('enabled', False))
    if native_safety:
        config['height']['preserve_all_on_support_failure'] = True
        config['alignment']['native_safety'] = config['native_safety']
        config['acm']['native_safety_enabled'] = True
    if native_mode:
        frozen_root = (ROOT / 'results' / 'M1_final_20260930').resolve()
        requested_output = Path(output).resolve()
        if requested_output == frozen_root or frozen_root in requested_output.parents:
            raise ValueError('SAM3 development must use an independent output directory')
    output = _prepare_output_dir(output, config)

    # 校验必要输入
    inputs = config['inputs']
    for k in ('buildings', 'image', 'dsm') if native_mode else ('buildings', 'image', 'dsm', 'model'):
        if not inputs.get(k) or not Path(inputs[k]).is_file():
            raise FileNotFoundError(f'Missing {k} input: {inputs.get(k)}')
    if native_mode and not Path(config['dl']['native_cache']).is_file():
        raise FileNotFoundError(f"Missing locked SAM3 native cache: {config['dl']['native_cache']}")

    # 加载可选的显式 ROI.  In preprocessing v2 this is the disjoint owner
    # coverage, while processing_roi is the larger context used for OSM/DL.
    if scope is None and inputs.get('roi'):
        import geopandas as gpd
        roi_p = Path(inputs['roi'])
        if not roi_p.is_file():
            raise FileNotFoundError(f'Missing ROI input: {roi_p}')
        scope = gpd.read_file(roi_p).to_crs(config['crs'])
        if scope.empty or scope.geometry.is_empty.all():
            raise ValueError('ROI input must contain at least one nonempty geometry')
    scope_union = scope.geometry.union_all() if scope is not None else None
    is_v2 = inputs.get('preprocessing_version') in {'v2', 'standalone_raw_v1'}
    context_union = scope_union
    ownership_catalog = None
    region_roi_union = scope_union
    if is_v2:
        import geopandas as gpd
        processing_p = Path(inputs.get('processing_roi', ''))
        if not processing_p.is_file():
            raise FileNotFoundError(f'Missing preprocessing v2 processing extent: {processing_p}')
        processing = gpd.read_file(processing_p).to_crs(config['crs'])
        if processing.empty or processing.geometry.is_empty.all():
            raise ValueError('Preprocessing v2 processing extent is empty')
        context_union = processing.geometry.union_all()

        region_roi_p = Path(inputs.get('region_roi', ''))
        ownership_p = Path(inputs.get('ownership_catalog', ''))
        if not region_roi_p.is_file() or not ownership_p.is_file():
            raise FileNotFoundError('Preprocessing v2 requires region ROI and ownership catalog')
        region_roi_union = gpd.read_file(region_roi_p).to_crs(config['crs']).geometry.union_all()
        ownership_catalog = gpd.read_file(ownership_p).to_crs(config['crs'])
        ownership_catalog = ownership_catalog.loc[ownership_catalog['region'].astype(str).eq(str(experiment['region']))].copy()
        if ownership_catalog.empty:
            raise ValueError(f'No ownership catalog rows for {experiment["region"]}')

    run_record = {
        'status': "running",
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'config': config,
        'code_provenance': _code_provenance(),
    }
    def save_run_record():
        (output / "run.json").write_text(json.dumps(run_record, ensure_ascii=False, indent=2), encoding="utf8")

    with _setup_logging(output) as logger:
        tracker = PipelineTracker(output, experiment, logger, native_audit=native_mode)
        visualization_dir = _prepare_visualization_dir(output, experiment['visualize'])
        support_reports = [] if experiment['save_intermediates'] else None
        instrumentation_enabled = bool(experiment.get('diagnostics_enabled', False) or native_safety)
        pipeline_reports = support_reports if support_reports is not None else (
            [] if instrumentation_enabled else None
        )
        roof_cache = {}

        def _estimate_roofs(df, dsm, stage_name, prev=None):
            """统一包装的屋顶高程估计，附带回滚告警与覆盖率统计"""
            before = len(df)
            res, rolled_back = estimate_roofs_checked(
                df, dsm, previous=prev, skip_unsupported=True,
                diagnostics=support_reports, stage=stage_name,
                cache=roof_cache, drop_threshold_m=config['height'].get('consistency_drop_m', 2.0),
                preserve_existing_on_support_failure=config['height'].get(
                    'preserve_existing_on_support_failure', False
                ),
                preserve_all_on_support_failure=native_safety,
                **config["height"]["roof"],
            )
            if rolled_back:
                logger.warning('Height consistency rollback stage=%s buildings=%d', stage_name, rolled_back)
            if len(res) < before:
                logger.warning('Skipped %d buildings without valid DSM roof support in %s', before - len(res), stage_name)
            return res

        def _guard(previous, current, stage):
            if not native_safety:
                return current
            return preserve_native_stage(previous, current, stage=stage, diagnostics=pipeline_reports,
                                         overlap_tolerance_m2=config['acm'].get('overlap_tolerance_m2', 0.0))

        try:
            save_run_record()

            # --- Stage 1: OSM 数据载入与筛选 ---
            tracker.start('Loading OSM data..')
            buildings = read_buildings(
                inputs["buildings"], id_field=inputs["id_field"],
                source=inputs["source"], target_crs=config["crs"],
                layer=inputs["layer"]
            )
            tracker.counts['n_osm_raw'] = len(buildings)
            uniq = exact_unique(buildings.sort_values('building_id').reset_index(drop=True))
            tracker.counts['n_osm_unique'] = len(uniq)

            if experiment['deduplicate_osm']:
                buildings = uniq
            if context_union is not None:
                buildings = buildings.loc[buildings.intersects(context_union)].copy()
            tracker.counts['n_osm_in_scope'] = len(buildings)

            if experiment['osm_fraction'] < 1:
                buildings = osm_subset(buildings, experiment['osm_fraction'], experiment['seed'])
            tracker.counts['n_osm_retained'] = len(buildings)
            if config['acm'].get('layered_osm_fallback_enabled', False):
                buildings['_osm_original_wkb'] = buildings.geometry.map(lambda g: g.wkb_hex)
            tracker.finish('osm', buildings)

            if buildings.empty and not config['dl'].get('enabled', True):
                logger.info("No in-scope OSM and completion disabled; evaluating an empty prediction")
            elif buildings.empty:
                logger.info("No in-scope OSM buildings; continuing with image-based completion")

            # --- Stage 2: 栅格上下文、投影与算法阶段 ---
            with ExitStack() as stack:
                image = stack.enter_context(rasterio.open(inputs["image"]))
                dsm = stack.enter_context(rasterio.open(inputs["dsm"]))
                metric_crs(dsm.crs)

                for sec in ('image', 'dl'):
                    if max(config[sec]['bands']) > image.count:
                        raise ValueError(f'{sec}.bands exceeds image band count')

                # 构建投影转换器
                to_ll = Transformer.from_crs(buildings.crs, 4326, always_xy=True)
                if rpc_projector is None:
                    rpc = stack.enter_context(RPCTransformer(image.rpcs))
                    forward_project = lambda pts: rpc_pixels(rpc, pts)
                    project_factory = None
                else:
                    forward_project = rpc_projector(image.rpcs)
                    def project_factory():
                        w_to_ll = Transformer.from_crs(buildings.crs, 4326, always_xy=True)
                        w_fwd = rpc_projector(image.rpcs)
                        return lambda xy, z: w_fwd(np.column_stack((*w_to_ll.transform(*np.asarray(xy).T), np.broadcast_to(z, len(xy)))))

                def project(xy, z):
                    lon, lat = to_ll.transform(*np.asarray(xy).T)
                    return forward_project(np.column_stack((lon, lat, np.broadcast_to(z, len(lon)))))
                project.rpc_metadata = image.rpcs

                # 计算 ROI 像素裁剪窗口
                pixel_window = None
                if context_union is not None:
                    roi_xy = np.asarray(context_union.envelope.exterior.coords)
                    dsm_sample = dsm.read(1, out_shape=(1, min(64, dsm.height), min(64, dsm.width)), masked=True).compressed()
                    finite = project(roi_xy, float(np.nanmedian(dsm_sample)))
                    finite = finite[np.isfinite(finite).all(axis=1)]
                    if len(finite):
                        pad = config['dl']['block_size']
                        x0 = max(0, int(np.floor(finite[:, 0].min())) - pad)
                        y0 = max(0, int(np.floor(finite[:, 1].min())) - pad)
                        x1 = min(image.width, int(np.ceil(finite[:, 0].max())) + pad)
                        y1 = min(image.height, int(np.ceil(finite[:, 1].max())) + pad)
                        if x1 > x0 and y1 > y0:
                            pixel_window = (x0, y0, x1 - x0, y1 - y0)
                            logger.info('DL ROI pixel window: x=%d y=%d width=%d height=%d', *pixel_window)

                cache_path = probability_cache_path(config, inputs, pixel_window)
                run_record['raster_metadata'] = {
                    name: {'width': ds.width, 'height': ds.height, 'bands': ds.count,
                           'dtype': list(ds.dtypes), 'resolution': list(ds.res), 'crs': str(ds.crs)}
                    for name, ds in (('image', image), ('dsm', dsm))
                }
                tracker.counts.update(n_mask_candidates=0, n_completed_candidates=0)

                # 阶段: 深度学习推理与建筑物补全
                tracker.start('completed')
                gradient = None
                precomputed = None
                can_overlap = (
                    not native_mode
                    and config['dl'].get('overlap_cpu', False)
                    and support_reports is None
                    and not config['alignment'].get('use_consensus', False)
                    and config['dl'].get('enabled', True)
                    and config['alignment']['enabled'] and config['acm']['enabled']
                )

                if can_overlap:
                    # 异步执行 DL，主线程重叠进行 CPU 几何计算
                    pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
                    originals = buildings.copy()

                    def _dl_task():
                        with rasterio.open(inputs['image']) as img_t, rasterio.open(inputs['dsm']) as dsm_t:
                            return extract_and_fuse(
                                originals, img_t, dsm_t, config=config['dl'], model_path=inputs['model'],
                                logger=logger, diagnostics=tracker.counts, pixel_window=pixel_window,
                                probability_cache=cache_path, visualization_dir=visualization_dir,
                                candidate_diagnostics=pipeline_reports,
                                ownership_catalog=ownership_catalog,
                                region_roi=region_roi_union,
                                source_tile=experiment['tile_id'],
                            )

                    future = pool.submit(_dl_task)
                    t_cpu = time.perf_counter()
                    gradient = image_gradient(image, config['image'])
                    init_rf = _estimate_roofs(originals, dsm, 'initial_roofs')
                    al_bldg = align_buildings(init_rf, dsm, gradient, project, config=config['alignment'],
                                              diagnostics=pipeline_reports,
                                              project_factory=project_factory, logger=logger)
                    al_rf = _estimate_roofs(al_bldg, dsm, 'registered_roofs', prev=init_rf)
                    ref_bldg = refine_buildings(al_rf, dsm, gradient, project, config=config['acm'],
                                                skip_unsupported=True, diagnostics=pipeline_reports,
                                                project_factory=project_factory,
                                                registration_config=config['alignment'])
                    ref_rf = _estimate_roofs(ref_bldg, dsm, 'refined_roofs', prev=al_rf)
                    precomputed = (init_rf, al_rf, al_rf, ref_rf)
                    logger.info('Overlapped OSM CPU work completed seconds=%.3f count=%d', time.perf_counter() - t_cpu, len(originals))
                    buildings = future.result()
                else:
                    if config['dl'].get('enabled', True):
                        buildings = extract_and_fuse(
                            buildings, image, dsm, config=config['dl'], model_path=inputs['model'],
                            logger=logger, diagnostics=tracker.counts,
                            artifact_dir=output if experiment['save_intermediates'] else None,
                            pixel_window=pixel_window, probability_cache=cache_path,
                            visualization_dir=visualization_dir,
                            candidate_diagnostics=pipeline_reports,
                            ownership_catalog=ownership_catalog,
                            region_roi=region_roi_union,
                            source_tile=experiment['tile_id'],
                            native_audit_dir=output if native_mode else None,
                        )

                if not is_v2 and scope_union is not None:
                    buildings = buildings.loc[buildings.intersects(scope_union)].copy()
                _save_visualization_vectors(buildings, visualization_dir, 'fused_unregistered', native_mode=native_mode)
                tracker.finish('completed', buildings)

                # 阶段: 初始屋顶高程
                tracker.start('initial_roofs')
                prev = buildings
                buildings = _estimate_roofs(buildings, dsm, 'initial_roofs')
                buildings = _guard(prev, buildings, 'initial_roofs')
                tracker.finish('initial_roofs', buildings, prev)
                fusion_initial = buildings.copy()

                # 共享梯度
                if gradient is None and (config['alignment']['enabled'] or config['acm']['enabled']):
                    gradient = image_gradient(image, config['image'])

                # 阶段: 配准 (Alignment)
                tracker.start('registered')
                prev = buildings
                if config["alignment"]["enabled"] and not buildings.empty:
                    def _run_align(rows):
                        return align_buildings(rows, dsm, gradient, project, config=config['alignment'],
                                               diagnostics=pipeline_reports, project_factory=project_factory, logger=logger)

                    reuse = experiment.get('registration_reuse')
                    if reuse:
                        import geopandas as gpd
                        source = Path(reuse)
                        source_record = json.loads((source / 'run.json').read_text(encoding='utf8'))
                        if source_record.get('status') != 'success':
                            raise ValueError('Registration reuse requires a completed source')
                        for section in ('inputs', 'dl', 'alignment', 'height', 'image', 'crs'):
                            if source_record['config'][section] != config[section]:
                                raise ValueError(f'Registration reuse scientific configuration differs: {section}')
                        if source_record['config']['acm'].get('overlap_tolerance_m2', 0.0) != config['acm'].get('overlap_tolerance_m2', 0.0):
                            raise ValueError('Registration reuse collision tolerance differs')
                        source_initial = gpd.read_file(source / 'stages.gpkg', layer='initial_roofs').set_index('building_id')
                        current_initial = buildings.set_index('building_id')
                        if set(source_initial.index) != set(current_initial.index):
                            raise ValueError('Registration reuse initial identities differ')
                        for uid in current_initial.index:
                            if (source_initial.loc[uid].geometry.wkb_hex != current_initial.loc[uid].geometry.wkb_hex
                                or not np.isclose(source_initial.loc[uid].roof_z, current_initial.loc[uid].roof_z, equal_nan=True)):
                                raise ValueError('Registration reuse initial geometry or roof differs')
                        buildings = gpd.read_file(source / 'stages.gpkg', layer='registered').to_crs(config['crs'])
                        run_record['registration_reused_from'] = str(source)
                        diagnostics_path = source / 'diagnostics.csv'
                        if pipeline_reports is not None and diagnostics_path.is_file():
                            source_reports = pd.read_csv(diagnostics_path, low_memory=False)
                            source_reports = source_reports.loc[source_reports.stage.astype(str).isin(['registration', 'consensus'])]
                            pipeline_reports.extend(source_reports.to_dict('records'))
                    else:
                        buildings = _run_align(buildings) if precomputed is None else reuse_stage(buildings, precomputed[0], precomputed[1], _run_align)
                    buildings = _estimate_roofs(buildings, dsm, 'registered_roofs', prev=prev)
                    buildings = _guard(prev, buildings, 'registered')

                reg_stat = buildings.get('registration_status', pd.Series(dtype=str))
                c_stat = buildings.get('consensus_status', pd.Series(dtype=str))
                tracker.counts['n_registered'] = int(reg_stat.isin(['searched', 'identity_retained']).sum())
                tracker.counts['n_consensus_overlap_rejected'] = int(c_stat.eq('rejected_overlap').sum())
                tracker.counts['n_consensus_zero_fallback'] = int(c_stat.eq('fallback_zero_energy').sum())
                _save_visualization_vectors(buildings, visualization_dir, 'registered', native_mode=native_mode)
                tracker.finish('registered', buildings, prev)

                # 阶段: ACM 细化 (Refinement)
                tracker.start('refined')
                prev = buildings
                if config["acm"]["enabled"] and not buildings.empty:
                    def _run_refine(rows):
                        return refine_buildings(rows, dsm, gradient, project, config=config['acm'],
                                                skip_unsupported=True, diagnostics=pipeline_reports,
                                                logger=logger, project_factory=project_factory,
                                                registration_config=config['alignment'])

                    buildings = _run_refine(buildings) if precomputed is None else reuse_stage(buildings, precomputed[2], precomputed[3], _run_refine)
                    _save_visualization_vectors(buildings, visualization_dir, 'acm_raw', native_mode=native_mode)
                    buildings = _estimate_roofs(buildings, dsm, 'refined_roofs', prev=prev)
                    buildings = _guard(prev, buildings, 'refined')
                else:
                    _save_visualization_vectors(buildings, visualization_dir, 'acm_raw', native_mode=native_mode)

                if config['dl'].get('quality_filter', {}).get('partition_overlap_enabled', False):
                    from .fusion_recovery import restore_failed_partitions
                    buildings = restore_failed_partitions(buildings, fusion_initial)
                ref_stat = buildings.get('refinement_status', pd.Series(dtype=str))
                tracker.counts['n_refined'] = int(ref_stat.isin(['accepted', 'evidence_accepted', 'native_instance_accepted']).sum())
                tracker.counts['n_refinement_overlap_rejected'] = int(ref_stat.eq('neighbor_overlap').sum())
                tracker.finish('refined', buildings, prev)

            # --- Stage 3: 导出与统计报告 ---
            tracker.start('export')
            tracker.counts['n_final_unique'] = len(exact_unique(buildings))
            run_record['stage_counts'] = tracker.counts

            for row in buildings.itertuples():
                r_stat = getattr(row, 'registration_status', '')
                if r_stat not in ('searched', 'identity_retained', ''):
                    tracker.failures.append({'building_id': row.building_id, 'stage': 'registration', 'reason': r_stat})
                a_stat = getattr(row, 'refinement_status', 'not_run')
                if a_stat not in ('accepted', 'evidence_accepted', 'native_instance_accepted', 'not_run',
                                  'evidence_rollback', 'evidence_unsupported',
                                  'rejected_low_iou_preserved',
                                  'partition_rollback',
                                  'refinement_skipped_support'):
                    tracker.failures.append({'building_id': row.building_id, 'stage': 'acm', 'reason': a_stat})

            if config['alignment']['enabled'] or config['acm']['enabled']:
                validate_buildings(buildings)

            # GeoPackage supports one active geometry. Preserve auxiliary
            # geometries as WKT attributes without changing pipeline geometries.
            export_buildings = buildings.copy()
            for column in export_buildings.columns:
                if column != export_buildings.geometry.name and str(export_buildings[column].dtype) == 'geometry':
                    export_buildings[column] = export_buildings[column].to_wkt()
            if native_mode:
                write_native_gpkg(export_buildings, output / "buildings.gpkg")
            else:
                export_buildings.to_file(output / "buildings.gpkg", layer="buildings", driver="GPKG", index=False)

            if config["export"]["shp"]:
                from shapely import force_3d
                shp = buildings[["building_id", "source", "geometry", "roof_z"]].rename(columns={"building_id": "bldg_id"}).copy()
                shp.geometry = [force_3d(g, z) for g, z in zip(shp.geometry, shp.roof_z)]
                shp.to_file(output / "buildings.shp", driver="ESRI Shapefile", index=False)

            tracker.finish('export', buildings)
            tracker.export_reports(support_reports, diagnostics=pipeline_reports if instrumentation_enabled else None)

            run_record.update(status="success", building_count=len(buildings))
            logger.info("Completed %d buildings", len(buildings))
            return buildings

        except BaseException as err:
            run_record.update(status="failed", error=f"{type(err).__name__}: {err}")
            logger.exception("Experiment failed during stage:%s", tracker.active_stage or "unknown")
            raise
        finally:
            native_provenance = output / 'native_candidate_provenance.json'
            if native_mode and native_provenance.is_file():
                run_record['native_candidate_provenance'] = json.loads(native_provenance.read_text(encoding='utf8'))
            run_record['runtime_seconds'] = time.perf_counter() - tracker.pipeline_started
            run_record["finished_utc"] = datetime.now(timezone.utc).isoformat()
            save_run_record()
