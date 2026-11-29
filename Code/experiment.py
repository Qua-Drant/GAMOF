"""实验元数据管理、数据集切片解析与 OSM 确定性子集采样"""

import hashlib
from pathlib import Path

import pandas as pd


def require_output_path(output, *, inputs=(), allow_existing=False, allow_scratch=False):
    """Keep new outputs separate from existing evidence and input trees."""
    root = Path(__file__).resolve().parents[1]
    output = Path(output).resolve()
    results = (root / 'results').resolve()
    temporary = allow_scratch and (root / 'scratch').resolve() in output.parents
    if results not in output.parents and not temporary:
        raise ValueError('Use an independent dated output directory below results')
    protected = [root / 'results/M1_final_20260930', root / 'results/study_20260929/truth']
    for source in [*protected, *map(Path, inputs)]:
        source = source.resolve()
        if output == source or source in output.parents or output in source.parents:
            raise ValueError(f'Output overlaps protected evidence or an input: {source}')
    if output.exists() and not allow_existing:
        raise FileExistsError(f'Output already exists; choose a new version: {output}')
    return output

EXPERIMENT_DEFAULTS = {
    "experiment_id": "legacy",
    "region": "",
    "seed": 20260909,
    "split": "development",
    "osm_fraction": 1.0,
    "save_intermediates": False,
    "visualize": False,
    "deduplicate_osm": False,
    "dataset_root": None,
    "tile_id": None,
}


def experiment_settings(config):
    """补齐实验默认配置字典，调用方应先在配置入口完成校验"""
    return EXPERIMENT_DEFAULTS | {"visualize": config.get("visualize", False)} | config.get("experiment", {})


def osm_subset(frame, fraction, seed):
    """
    按建筑 ID 与随机种子的哈希摘要排序截取子集。
    保证不同采样比例具有严格的递进包含关系，且采样结果与原始行顺序完全解耦。
    """
    if fraction >= 1.0:
        return frame.copy()
    if fraction <= 0.0 or frame.empty:
        return frame.iloc[:0].copy()

    # 提前提取 ID 并计算哈希，避免在排序 key 中频繁调用极慢的 .iloc
    ids = frame["building_id"].astype(str).values
    hashes = [hashlib.sha256(f"{seed}:{bid}".encode()).hexdigest() for bid in ids]
    order = sorted(range(len(frame)), key=lambda i: hashes[i])

    k = int(len(frame) * fraction)
    return frame.iloc[order[:k]].copy()


def dataset_tile(config, tile_id=None):
    """根据 Dataset 根目录下的 metadata.csv 解析并绑定指定切片的数据路径与实验参数"""
    experiment = experiment_settings(config)
    if not experiment.get("dataset_root"):
        raise ValueError("experiment.dataset_root is required")

    root = Path(experiment["dataset_root"]).resolve()
    metadata_df = pd.read_csv(root / "metadata.csv", dtype=str).fillna("")

    target_id = str(tile_id or experiment.get("tile_id") or "")
    if not target_id:
        raise ValueError("Select a dataset tile with experiment.tile_id or --tile")

    rows = metadata_df.loc[metadata_df["tile_id"] == target_id]
    if len(rows) != 1:
        raise ValueError(f"Unknown dataset tile: {target_id}")

    row = rows.iloc[0]
    expected_region = experiment.get('expected_region')
    if expected_region and str(row.region) != expected_region:
        raise ValueError(f"Tile {target_id} belongs to {row.region}, but this configuration requires {expected_region}")
    tile_dir = root / str(row.dataset_path).replace("\\", "/")
    truth_path = root / "truth" / f"{row.tile_id}.gpkg"

    files = {
        "image": tile_dir / "image.tif",
        "dsm": tile_dir / "dsm.tif",
        "buildings": tile_dir / "osm.gpkg",
        "roi": tile_dir / "coverage.gpkg",
    }

    # preprocessing v2 keeps the owner coverage separate from the larger
    # processing context.  The extra paths are optional so legacy Dataset/
    # experiments retain their exact loader behaviour.
    preprocessing_version = str(row.get("preprocessing_version", ""))
    is_v2 = preprocessing_version in {"v2", "standalone_raw_v1"}
    if is_v2:
        files.update({
            "processing_roi": tile_dir / "processing_extent.gpkg",
            "ownership": tile_dir / "ownership.gpkg",
            "region_roi": root / "regions" / str(row.region) / "roi.gpkg",
            "ownership_catalog": root / "ownership.gpkg",
        })

    missing = [str(p) for p in (*files.values(), truth_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing dataset files: {', '.join(missing)}")

    # 注入切片文件路径与固定图层属性
    resolved = dict(config)
    resolved["inputs"] = dict(config.get("inputs", {})) | {
        **{k: str(v) for k, v in files.items()},
        "id_field": "building_id",
        "source": "OSM",
        "layer": "osm",
    }
    resolved["inputs"]["preprocessing_version"] = preprocessing_version if is_v2 else "legacy"
    resolved["crs"] = row.crs

    # 动态匹配源影像波段
    bands = [int(b) for b in str(row.source_bands).split(",") if b.strip().isdigit()]
    # standalone_raw_v1 writes the source-band mean as one grayscale band;
    # source_bands describes provenance, not indexes in the saved tile.
    if preprocessing_version == "standalone_raw_v1":
        bands = [1]
    if bands:
        resolved["image"] = dict(config.get("image", {})) | {"bands": bands}
        resolved["dl"] = dict(config.get("dl", {})) | {"bands": bands}

    resolved["experiment"] = experiment | {
        "region": row.region,
        "split": row.dataset_group,
        "tile_id": row.tile_id,
        "dataset_group": row.dataset_group,
        "preprocessing_version": preprocessing_version if is_v2 else "legacy",
    }

    meta_out = row.to_dict() | {
        "truth": str(truth_path),
        "coverage": str(files["roi"]),
    }
    return resolved, meta_out
