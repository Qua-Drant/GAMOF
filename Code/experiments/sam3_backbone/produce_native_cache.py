"""Produce individual SAM3 masks with the declared window and pixel protocol.

The pixel/cache writer can be tested without importing the neural runtime.
"""
from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.errors import NotGeoreferencedWarning
from rasterio.features import shapes
from rasterio.transform import Affine
from rasterio.windows import Window
from shapely.geometry import GeometryCollection, MultiPolygon, mapping, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from Code.native_candidates import PIXEL_CONTRACT, SCHEMA_VERSION, polygonize_native_mask
if __package__:
    from .prepare_upgrade import SAM3_COMMIT, write_json
else:
    from prepare_upgrade import SAM3_COMMIT, write_json


def positions(length, size=512, stride=384):
    last = max(0, length - size)
    return sorted(set(range(0, last + 1, stride)) | {last})


def mask_polygon(mask):
    """Polygonize one native mask independently, keeping holes/components."""
    if mask.dtype != bool or mask.ndim != 2:
        raise ValueError("Native masks must be 2D booleans at unresized window shape")
    return polygonize_native_mask(mask)[0]


def write_tile_cache(image_path, dsm_path, tile_id, folder, predict, *, runtime=None):
    """predict(PIL RGB) -> boolean N,H,W masks and finite N-vector scores."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    output = folder / "cache.json"
    payload = {"schema_version": SCHEMA_VERSION, "tile_id": tile_id, "state": "failed",
               "pixel_contract": PIXEL_CONTRACT, "windows": [],
               "candidate_protocol_id": "sam3-native-w512-stride384-v1",
               "model": {"name": "SAM3", "source_commit": (runtime or {}).get("source_commit", SAM3_COMMIT),
                         "checkpoint_path": (runtime or {}).get("checkpoint")},
               "inference": {"prompt": "building", "confidence_threshold": 0.5, "bands": [1],
                             "input_kind": "raw_uint8", "single_band_policy": "repeat_three_channels",
                             "external_window_hw": [512, 512], "internal_resize_hw": [1008, 1008],
                             "compile": False, "precision": "CUDA bfloat16", "stride_px": 384},
               "producer": {"script": str(Path(__file__).resolve()), "runtime": runtime or {},
                            "native_id_definition": "output ordinal of the official image processor within a locked window; no tracking ID is supplied by its API"}}
    try:
        with rasterio.open(image_path) as image:
            if image.count != 1 or image.dtypes != ("uint8",):
                raise ValueError("This version is locked to the project's saved single-band uint8 tiles")
            if image.rpcs is None:
                raise ValueError("Raw tile has no RPC metadata")
            payload["image"] = {"path": str(Path(image_path).resolve()), "width": image.width,
                                "height": image.height, "count": image.count, "dtype": list(image.dtypes)}
            payload["dsm"] = {"path": str(Path(dsm_path).resolve())}
            for y in positions(image.height):
                for x in positions(image.width):
                    window_id = f"x{x}_y{y}_w512_h512"
                    window = Window(x, y, 512, 512)
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
                        data = image.read(1, window=window, boundless=True, fill_value=0)
                        valid = image.read_masks([1], window=window, boundless=True).all(axis=0)
                    support, support_audit = polygonize_native_mask(valid)
                    record = {"window_id": window_id, "pixel_window": [x, y, 512, 512], "state": "empty",
                              "valid_support": mapping(support), "valid_support_vectorization": support_audit,
                              "instances": [], "producer_rejections": []}
                    payload["windows"].append(record)
                    if not valid.any():
                        record["empty_reason"] = "no_valid_image_support; model not called"
                        continue
                    rgb = np.repeat(data[:, :, None], 3, axis=2)
                    masks, scores = predict(Image.fromarray(rgb))
                    masks, scores = np.asarray(masks), np.asarray(scores)
                    if (masks.dtype != bool or masks.ndim != 3 or masks.shape[1:] != (512, 512)
                            or scores.shape != (len(masks),) or not np.isfinite(scores).all()
                            or ((scores < 0) | (scores > 1)).any()):
                        raise ValueError("Official predictor returned incompatible mask/score shapes or values")
                    masks_path = folder / (window_id + ".npz")
                    np.savez_compressed(masks_path, masks=masks, scores=scores)
                    record["native_masks"] = {"path": masks_path.name,
                                              "raw_instance_count": len(masks)}
                    for ordinal, (mask, score) in enumerate(zip(masks, scores)):
                        native_id = f"output_{ordinal:04d}"
                        geom, vectorization = polygonize_native_mask(mask)
                        if geom.is_empty:
                            record["producer_rejections"].append({"native_instance_id": native_id, "score": float(score),
                                                                  "reason": "native_mask_empty", "raw_mask_preserved": True})
                            continue
                        record["instances"].append({"native_instance_id": native_id, "score": float(score),
                                                    "pixel_geometry": mapping(geom), "pixel_vectorization": vectorization})
                    record["state"] = "success" if record["instances"] else "empty"
            payload["state"] = "success" if any(w["instances"] for w in payload["windows"]) else "empty"
            write_json(output, payload)
            write_json(folder / "completion.json", {"state": "cache_written",
                                                    "windows": len(payload["windows"]),
                                                    "native_polygons": sum(len(w["instances"]) for w in payload["windows"]),
                                                    "formal_status": "pending_common_mapping_and_development_validation"})
            return output
    except Exception as error:
        payload["state"] = "failed"
        payload["failure_reason"] = repr(error)
        write_json(output, payload)
        write_json(folder / "completion.json", {"state": "failed", "error": repr(error)})
        raise


def official_predictor(repo, checkpoint):
    """Load the supplied local checkout/checkpoint, with no implicit download."""
    repo, checkpoint = Path(repo).resolve(), Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    sys.path.insert(0, str(repo))
    torch = importlib.import_module("torch")
    sam3 = importlib.import_module("sam3")
    if not Path(sam3.__file__).resolve().is_relative_to(repo):
        raise ValueError("Python imported SAM3 from a different source tree")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This protocol requires CUDA bfloat16; do not silently switch precision/hardware")
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model = build_sam3_image_model(checkpoint_path=str(checkpoint), load_from_HF=False, device="cuda", compile=False)
    processor = Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=0.5)

    def predict(image):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(image)
            result = processor.set_text_prompt(prompt="building", state=state)
        return result["masks"][:, 0].detach().cpu().numpy().astype(bool), result["scores"].detach().float().cpu().numpy()

    runtime = {"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
               "gpu": torch.cuda.get_device_name(), "source_checkout": str(repo),
               "source_commit": revision, "checkpoint": str(checkpoint)}
    return predict, runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam3-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tile", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    from Code.experiment import require_output_path
    args.output_root = require_output_path(args.output_root, inputs=[args.sam3_repo, args.checkpoint, ROOT / "Dataset"], allow_existing=True)
    metadata = pd.read_csv(ROOT / "Dataset/metadata.csv")
    rows = metadata.loc[metadata["tile_id"].eq(args.tile)]
    if len(rows) != 1:
        raise ValueError("Unknown or nonunique tile ID")
    tile = ROOT / "Dataset" / rows.iloc[0]["dataset_path"]
    if (args.output_root / args.tile).exists():
        raise FileExistsError("Tile cache already exists; reuse it for geometry ablations or choose a new cache version")
    predict, runtime = official_predictor(args.sam3_repo, args.checkpoint)
    path = write_tile_cache(tile / "image.tif", tile / "dsm.tif", args.tile, args.output_root / args.tile,
                            predict, runtime=runtime)
    print(path)


if __name__ == "__main__":
    main()
