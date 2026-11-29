"""Run three shared-cache development routes without old result directories.

This is a tile development executor, not the formal regional evaluator.
Regional ownership/stitching and the two final cleanup stages remain separate.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from Code.extraction import fuse_polygons
from Code.geometry import exact_unique, read_buildings, write_native_gpkg
from Code.native_candidates import prepare_native_candidates, write_native_audit
from Code.pipeline import run, validate_config
from Code.experiment import dataset_tile, require_output_path
if __package__:
    from .prepare_upgrade import write_json
    from .produce_native_cache import positions
else:
    from prepare_upgrade import write_json
    from produce_native_cache import positions

VARIANTS = ("full", "no_consensus", "dsm_score_off", "no_contour_deformation", "no_quality_screening", "osm_geometry_only")
MAPPING_POLICIES = ("reject_invalid", "coherent_roof_fallback_v1")


def apply_variant(config, variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown predeclared mechanism route")
    config["experiment"]["mechanism_variant"] = variant
    if variant == "no_consensus":
        config["alignment"]["use_consensus"] = False
    elif variant == "dsm_score_off":
        config["alignment"]["height_weight"] = 0.0
    elif variant == "no_contour_deformation":
        config["acm"]["deformation_enabled"] = False
    elif variant == "no_quality_screening":
        config["dl"]["quality_filter"].update(enabled=True, screening_enabled=False, smoothing_enabled=True)
    elif variant == "osm_geometry_only":
        config["dl"]["quality_filter"].update(enabled=True, screening_enabled=True, smoothing_enabled=False)
        config["alignment"]["geometry_update_existing_only"] = True
        config["acm"].update(deformation_enabled=True, deformation_existing_only=True)
    validate_config(config)
    return config


def configuration(tile_id, cache, *, source_lock=None, whitelist=None, variant="full", mapping_policy="reject_invalid"):
    cache = Path(cache).resolve()
    payload = json.loads(cache.read_text(encoding="utf-8"))
    if payload.get("candidate_protocol_id") != "sam3-native-w512-stride384-v1":
        raise ValueError("This development runner only accepts the declared new window protocol")
    if payload.get("tile_id") != tile_id or payload.get("model", {}).get("name") != "SAM3":
        raise ValueError("Cache model or tile identity differs from the requested SAM3 tile")
    expected = {(x, y, 512, 512) for y in positions(payload["image"]["height"])
                for x in positions(payload["image"]["width"])}
    actual = [tuple(w["pixel_window"]) for w in payload["windows"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Cache lacks complete uniquely declared full-tile window coverage")
    base = json.loads((ROOT / "configs/sam3_backbone/M1_pipeline_config.json").read_text(encoding="utf-8"))
    config = copy.deepcopy(base)
    config["experiment"].update(dataset_root=str(ROOT / "Dataset"), tile_id=tile_id,
                                experiment_id="SAM3_NATIVE_DEVELOPMENT_V1", save_intermediates=True,
                                visualize=False, diagnostics_enabled=True)
    # Resolve the new tile, but validate only the original public schema before
    # dataset_tile injects its internal processing/ownership fields.
    config["inputs"]["model"] = None
    config["dl"].update(backbone="sam3_native_cache", output_kind="native_instances", native_cache=str(cache),
                         source_commit=payload["model"].get("source_commit"),
                         prompt="building", confidence_threshold=0.5, native_dedup_iou=0.5,
                         native_dedup_containment=0.9, overlap_cpu=False)
    config["alignment"]["workers"] = 4
    config["acm"]["workers"] = 2
    if mapping_policy not in MAPPING_POLICIES:
        raise ValueError("Unknown declared shared native mapping policy")
    config["dl"]["native_mapping_policy"] = mapping_policy
    if whitelist is not None:
        whitelist = Path(whitelist).resolve()
        config["dl"].update(native_candidate_whitelist=str(whitelist))
    apply_variant(config, variant)
    resolved, metadata = dataset_tile(config, tile_id)
    return resolved, metadata


def execute(tile_id, cache, output_root, *, interface_only=False, source_lock=None, whitelist=None, variant="full", formal_lock=None, mapping_policy="reject_invalid", phase="development"):
    config, metadata = configuration(tile_id, cache, source_lock=source_lock, whitelist=whitelist, variant=variant, mapping_policy=mapping_policy)
    if phase not in {"development", "test"}:
        raise ValueError("Unknown experimental phase")
    if not interface_only and (metadata["split"] == "brooklyn_dev") != (phase == "development"):
        raise ValueError("Performance development is restricted to the 29 Brooklyn development tiles; use --phase test for formal tiles")
    if formal_lock is not None:
        plan = json.loads(Path(formal_lock).read_text(encoding="utf-8"))
        if (tile_id not in plan.get("tiles", []) or variant not in plan.get("variants", [])
                or plan.get("mapping_policy") != mapping_policy):
            raise ValueError("Requested tile, variant or mapping policy is outside the supplied experiment plan")
    config["experiment"]["phase"] = phase
    input_paths = [Path(cache).resolve().parent, ROOT / "Dataset", ROOT / "models"]
    input_paths += [Path(config["inputs"][key]) for key in ("image", "dsm", "buildings", "roi", "processing_roi", "ownership_catalog", "region_roi")
                    if config["inputs"].get(key)]
    input_paths += [Path(path) for path in (whitelist, formal_lock) if path is not None]
    output_root = require_output_path(output_root, inputs=input_paths, allow_existing=True,
                                      allow_scratch=interface_only)
    progress = output_root / "progress.json"
    if progress.is_file() and json.loads(progress.read_text(encoding="utf8")).get("state") == "batch_complete":
        raise FileExistsError("Completed batch output is read-only; choose a new output version")
    folder = output_root / tile_id
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "configuration.json", config)
    write_json(folder / "status.json", {"state": "running", "phase": phase, "scope": "tile geometry execution; regional metrics evaluated separately"})
    common = folder / "common"
    common.mkdir()
    audit = []
    try:
        with rasterio.open(config["inputs"]["image"]) as image, rasterio.open(config["inputs"]["dsm"]) as dsm:
            candidates, provenance = prepare_native_candidates(image, dsm, config=config["dl"], source_tile=tile_id,
                                                              target_crs=config["crs"], audit=audit)
        write_native_audit(common, audit, provenance)
        write_native_gpkg(candidates, common / "sam3_standalone.gpkg")
        osm = read_buildings(config["inputs"]["buildings"], id_field="building_id", source="OSM",
                             target_crs=config["crs"], layer="osm")
        osm = exact_unique(osm.sort_values("building_id").reset_index(drop=True))
        processing = gpd.read_file(config["inputs"]["processing_roi"]).to_crs(config["crs"]).geometry.union_all()
        osm = osm.loc[osm.intersects(processing)].copy()
        ownership = gpd.read_file(config["inputs"]["ownership_catalog"]).to_crs(config["crs"])
        ownership = ownership.loc[ownership["region"].eq(config["experiment"]["region"])].copy()
        region_roi = gpd.read_file(config["inputs"]["region_roi"]).to_crs(config["crs"]).geometry.union_all()
        attrs = [row.drop(labels=["geometry", "building_id", "source"]).to_dict() for _, row in candidates.iterrows()]
        fusion_audit = []
        fusion = fuse_polygons(osm, list(candidates.geometry), candidate_metadata=attrs,
                               candidate_audit=fusion_audit, ownership_catalog=ownership,
                               region_roi=region_roi, source_tile=tile_id)
        write_native_gpkg(fusion, common / "osm_sam3_zero_overlap.gpkg")
        write_native_audit(folder / "simple_fusion_audit", fusion_audit, provenance)
        if interface_only:
            write_json(folder / "status.json", {"state": "interface_complete", "common_candidate_count": len(candidates),
                                                "common_mapping_state": provenance.get("common_state"),
                                                "scope": "input/mapping/fusion only; no geometry update or truth-based scoring"})
            return
        final = run(config, folder / "gamof_sam3_tile")
        write_json(folder / "status.json", {"state": "tile_development_complete", "common_candidate_count": len(candidates),
                                            "common_mapping_state": provenance.get("common_state"),
                                            "simple_fusion_rows": len(fusion), "gamof_rows": len(final),
                                            "phase": phase, "formal_status": "pending_region_stitching_cleanup_and_evaluation"})
    except Exception as error:
        write_native_audit(common, audit)
        write_json(folder / "status.json", {"state": "failed", "error": repr(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--interface-only", action="store_true")
    parser.add_argument("--source-lock", type=Path, help="Accepted for older commands; no integrity checks are performed")
    parser.add_argument("--whitelist", type=Path, help="Locked common regional candidate membership, before method-specific gates")
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--formal-lock", type=Path, help="Optional historical experiment plan; only tile/variant/policy membership is read")
    parser.add_argument("--phase", choices=["development", "test"], default="development")
    parser.add_argument("--mapping-policy", choices=MAPPING_POLICIES, default="reject_invalid")
    args = parser.parse_args()
    execute(args.tile, args.cache, args.output_root, interface_only=args.interface_only,
            source_lock=args.source_lock, whitelist=args.whitelist, variant=args.variant, formal_lock=args.formal_lock,
            mapping_policy=args.mapping_policy, phase=args.phase)


if __name__ == "__main__":
    main()
