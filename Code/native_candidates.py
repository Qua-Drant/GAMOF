"""SAM3 instance caches; keep identity, holes and mapping provenance.

This module consumes pixel polygons from individual native masks. It neither
loads a SAM3 model nor forms a semantic union. A cache producer must preserve
the unresized mask boundary in local window pixel-corner coordinates.
"""

import hashlib
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rasterio.errors import NotGeoreferencedWarning, TransformWarning
from rasterio.features import rasterize, shapes
from rasterio.transform import Affine, RPCTransformer
from rasterio.windows import Window
from shapely import get_coordinates, make_valid
from shapely.affinity import translate
from shapely.geometry import GeometryCollection, MultiPolygon, box, mapping, shape
from shapely.ops import transform, unary_union
from shapely.validation import explain_validity

from .geometry import project_geometry
from .raster import polygon_support, polygon_values


SCHEMA_VERSION = "gamof-native-instance-cache-v1"
PIXEL_CONTRACT = {
    "axes": "xy_col_row",
    "origin": "window_upper_left",
    "units": "pixel",
    "boundary": "pixel_corners",
    "resize_applied": False,
}
NATIVE_OPTIONS = {
    "native_cache", "prompt", "confidence_threshold",
}
NATIVE_OPTIONAL = {
    "native_dedup_iou", "native_dedup_containment",
    "native_candidate_whitelist", "native_mapping_policy",
    "source_commit", "checkpoint_path",
    # Read older saved configurations without enforcing their integrity fields.
    "native_cache_sha256", "checkpoint_sha256", "source_sha256",
    "native_candidate_whitelist_sha256",
}
WHITELIST_SCHEMA_VERSION = "gamof-native-candidate-whitelist-v1"
COHERENT_ROOF_SETTINGS = {"quantile": .9, "erosion_m": .5, "min_samples": 4,
                         "min_valid_fraction": .8, "max_height_estimation_rounds": 1}


class NativeCandidateError(ValueError):
    """A failed/invalid cache or projection is distinct from a valid empty tile."""


class NativeProjectionSupportError(NativeCandidateError):
    """Per-instance unusable mapping, rather than cache/model/setup failure."""


def validate_native_config(config):
    """Validate cache-only settings without requiring model weights locally."""
    for key in NATIVE_OPTIONS:
        if key not in config:
            raise NativeCandidateError(f"SAM3 native cache configuration requires {key}")
    if not isinstance(config["native_cache"], str) or not config["native_cache"]:
        raise NativeCandidateError("native_cache must name a JSON file")
    if not isinstance(config["prompt"], str) or not config["prompt"].strip():
        raise NativeCandidateError("SAM3 prompt is missing")
    threshold = config["confidence_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise NativeCandidateError("Invalid SAM3 confidence_threshold")
    if config.get("output_kind") != "native_instances":
        raise NativeCandidateError("SAM3 cache requires output_kind=native_instances")
    if config.get("split_necks_px", 0):
        raise NativeCandidateError("Do not split native SAM3 masks into semantic components")
    for key, default in (("native_dedup_iou", .5), ("native_dedup_containment", .9)):
        value = config.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 < value <= 1:
            raise NativeCandidateError(f"{key} must be in (0,1]")
    if "native_candidate_whitelist" in config:
        if not isinstance(config["native_candidate_whitelist"], str) or not config["native_candidate_whitelist"]:
            raise NativeCandidateError("native_candidate_whitelist must name a JSON selection file")
    if config.get("native_mapping_policy", "reject_invalid") not in {"reject_invalid", "coherent_roof_fallback_v1"}:
        raise NativeCandidateError("Unknown native_mapping_policy")
    return config


def append_audit(audit, *, stage, reason, record=None, **extra):
    item = {"stage": stage, "reason": reason}
    if record is not None:
        item.update({
            "building_id": record.uid, "candidate_uid": record.uid,
            "native_instance_id": record.native_instance_id,
            "source_tile": record.tile_id, "window_id": record.window_id,
            "native_score": record.score,
        })
    item.update(extra)
    audit.append(item)


@dataclass(frozen=True)
class NativeCandidate:
    uid: str
    tile_id: str
    window_id: str
    native_instance_id: str
    score: float
    pixel_window: tuple
    pixel_geometry: object
    support_geometry: object
    provenance: dict

    def attributes(self):
        """GeoPackage-compatible scalar fields that survive later stages."""
        return {
            "candidate_uid": self.uid,
            "extractor": "SAM3",
            "native_instance_id": self.native_instance_id,
            "native_score": self.score,
            "source_tile": self.tile_id,
            "native_window_id": self.window_id,
            "native_pixel_window": json.dumps(self.pixel_window),
            "native_pixel_geometry_wkb": self.pixel_geometry.wkb_hex,
            "native_valid_support_wkb": self.support_geometry.wkb_hex,
            "model_source_commit": self.provenance["model"].get("source_commit"),
            **self.edge_diagnostics(),
        }

    def edge_diagnostics(self):
        """Report possible window truncation without changing the v1 policy."""
        window_boundary = box(0, 0, self.pixel_window[2], self.pixel_window[3]).boundary
        return {
            "native_touches_window_edge": bool(self.pixel_geometry.intersects(window_boundary)),
            "native_window_edge_distance_px": float(self.pixel_geometry.distance(window_boundary)),
            "native_window_edge_contact_length_px": float(self.pixel_geometry.boundary.intersection(window_boundary).length),
            "native_touches_valid_support_edge": bool(self.pixel_geometry.intersects(self.support_geometry.boundary)),
        }


def polygonize_native_mask(mask):
    """Represent one boolean mask exactly; expose any topology normalization.

    Pixel membership and area are verified against the original mask. A weakly
    simple raster contour may be made valid only when those checks pass; its
    original vector WKB and normalization reason remain in the returned audit.
    No dilation, smoothing, component deletion or hole filling is permitted.
    """
    if not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.ndim != 2 or min(mask.shape) < 1:
        raise NativeCandidateError("Native masks must be nonempty-shape 2D boolean arrays")
    parts = [shape(geom) for geom, value in shapes(mask.astype("uint8"), mask=mask,
                                                 transform=Affine.identity(), connectivity=4) if value]
    raw = parts[0] if len(parts) == 1 else MultiPolygon(parts) if parts else GeometryCollection()
    normalized = not raw.is_valid
    geometry = raw
    normalization_audit = {"method": "rasterio_shapes_connectivity4",
                           "normalization": "not_needed", "raw_vector_wkb": None,
                           "discarded_nonarea_parts": 0}
    if normalized:
        repaired = make_valid(raw)
        polygons, discarded = [], []

        def collect(geom):
            if geom.geom_type == "Polygon":
                polygons.append(geom)
            elif geom.geom_type in {"MultiPolygon", "GeometryCollection"}:
                for component in geom.geoms:
                    collect(component)
            elif not geom.is_empty:
                discarded.append(geom)

        collect(repaired)
        geometry = unary_union(polygons) if polygons else GeometryCollection()
        normalization_audit.update(normalization="make_valid_polygonal_exact_pixel_support",
                                   raw_vector_wkb=raw.wkb_hex,
                                   discarded_nonarea_parts=len(discarded))
    pixel_count = int(mask.sum())
    if pixel_count == 0:
        if not geometry.is_empty:
            raise NativeCandidateError("Empty mask vectorization unexpectedly has geometry")
        roundtrip = np.zeros(mask.shape, dtype=bool)
    else:
        if geometry.geom_type not in {"Polygon", "MultiPolygon"} or geometry.is_empty or not geometry.is_valid:
            raise NativeCandidateError("Native mask topology cannot be represented as valid polygons")
        coordinates = get_coordinates(geometry)
        if not np.isfinite(coordinates).all() or not np.array_equal(coordinates, np.rint(coordinates)):
            raise NativeCandidateError("Native mask polygon boundaries must remain on integer pixel corners")
        polygon_parts = (geometry,) if geometry.geom_type == "Polygon" else geometry.geoms
        for polygon in polygon_parts:
            for ring in (polygon.exterior, *polygon.interiors):
                edges = np.diff(np.asarray(ring.coords), axis=0)
                if not np.all((edges[:, 0] == 0) | (edges[:, 1] == 0)):
                    raise NativeCandidateError("Native mask polygons must retain axis-aligned pixel edges")
        roundtrip = rasterize([(geometry, 1)], out_shape=mask.shape, transform=Affine.identity(),
                              fill=0, dtype="uint8", all_touched=False).astype(bool)
    if abs(geometry.area - pixel_count) > 1e-8 or not np.array_equal(roundtrip, mask):
        raise NativeCandidateError("Native mask topology normalization changed pixel membership or area")
    normalization_audit.update(pixel_count=pixel_count, polygon_area_px2=float(geometry.area),
                               area_verified=True, mask_roundtrip_verified=True,
                               normalized=normalized)
    return geometry, normalization_audit


def _polygon(value, label, *, allow_empty=False):
    try:
        geometry = shape(value)
    except (KeyError, TypeError, ValueError) as exc:
        raise NativeCandidateError(f"Invalid {label} GeoJSON") from exc
    if allow_empty and geometry.is_empty:
        return geometry
    if geometry.geom_type not in {"Polygon", "MultiPolygon"} or geometry.is_empty or not geometry.is_valid or geometry.has_z or not np.isfinite(get_coordinates(geometry)).all():
        raise NativeCandidateError(f"{label} must be valid finite 2D Polygon/MultiPolygon with holes intact")
    return geometry


def _state(item, label):
    state = item.get("state")
    if state == "failed":
        if not isinstance(item.get("failure_reason"), str) or not item["failure_reason"].strip():
            raise NativeCandidateError(f"{label} failure has no failure_reason")
        raise NativeCandidateError(f"{label} failed: {item['failure_reason']}")
    if state not in {"success", "empty"}:
        raise NativeCandidateError(f"{label} requires explicit success/empty/failed state")
    return state


def _current_support(image, pixel_window, bands):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
        valid = image.read_masks(bands, window=Window(*pixel_window), boundless=True).all(axis=0)
    # The validity polygon uses the same exact pixel support representation.
    return polygonize_native_mask(valid)[0]


def _verify_archived_masks(window, cache_path):
    """Check the optional raw-mask archive's array and polygon contracts."""
    archive = window.get("native_masks")
    if archive is None:
        return None
    if not isinstance(archive, dict) or not isinstance(archive.get("path"), str) or Path(archive["path"]).is_absolute():
        raise NativeCandidateError("native_masks requires a relative archive path")
    base = cache_path.parent.resolve()
    path = (base / archive["path"]).resolve()
    if not path.is_relative_to(base):
        raise NativeCandidateError("Native mask archive must stay within the cache directory")
    with np.load(path, allow_pickle=False) as data:
        masks, scores = data["masks"], data["scores"]
        height, width = window["pixel_window"][3], window["pixel_window"][2]
        if (masks.dtype != bool or masks.ndim != 3 or masks.shape[1:] != (height, width)
                or scores.shape != (len(masks),) or not np.isfinite(scores).all()
                or np.any(scores < 0) or np.any(scores > 1)
                or archive.get("raw_instance_count") != len(masks)):
            raise NativeCandidateError("Archived native masks/score shapes or count violate the window contract")
        instances = {item["native_instance_id"]: item for item in window["instances"]}
        rejected = {item.get("native_instance_id"): item for item in window.get("producer_rejections", [])}
        expected_ids = {f"output_{index:04d}" for index in range(len(masks))}
        if set(instances) | set(rejected) != expected_ids or set(instances) & set(rejected):
            raise NativeCandidateError("Archived official output ordinals disagree with polygon/rejection records")
        for index, (mask, score) in enumerate(zip(masks, scores)):
            native_id = f"output_{index:04d}"
            if native_id in rejected:
                if mask.any() or rejected[native_id].get("reason") != "native_mask_empty":
                    raise NativeCandidateError("Producer rejection disagrees with its archived native mask")
                continue
            instance = instances[native_id]
            raw, _ = polygonize_native_mask(mask)
            if not raw.equals(shape(instance["pixel_geometry"])) or float(score) != instance["score"]:
                raise NativeCandidateError("Native polygon/score disagrees with its archived individual mask")
    return {"window_id": window["window_id"], "path": str(path),
            "raw_instance_count": archive["raw_instance_count"]}


def load_native_cache(image, dsm, *, config, source_tile, audit=None):
    """Check cache structure, image dimensions and explicit producer failures.

    Windows and instances remain independent. Partial valid support rejects the
    individual candidate with an audit entry; it is never silently clipped.
    """
    audit = [] if audit is None else audit
    try:
        validate_native_config(config)
        path = Path(config["native_cache"])
        payload = json.loads(path.read_text(encoding="utf8"))
        if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
            raise NativeCandidateError(f"Native cache requires schema_version={SCHEMA_VERSION}")
        tile_id = payload.get("tile_id")
        if not isinstance(tile_id, str) or not tile_id or tile_id != str(source_tile or ""):
            raise NativeCandidateError("Native cache tile_id differs from the selected tile")
        state = _state(payload, f"tile {tile_id}")
        if payload.get("pixel_contract") != PIXEL_CONTRACT:
            raise NativeCandidateError("Native cache pixel contract must be unresized local window pixel corners (x=column,y=row)")
        model = payload.get("model", {})
        if model.get("name") != "SAM3":
            raise NativeCandidateError("Native cache model must be SAM3")
        metadata = payload.get("image", {})
        expected_image = {
            "width": image.width, "height": image.height,
            "count": image.count, "dtype": list(image.dtypes),
        }
        if any(metadata.get(key) != value for key, value in expected_image.items()):
            raise NativeCandidateError("Native cache image dimensions, bands or dtype differ from the active raw raster")
        inference = payload.get("inference", {})
        if (inference.get("prompt") != config["prompt"]
                or inference.get("confidence_threshold") != config["confidence_threshold"]
                or inference.get("bands") != list(config["bands"])
                or inference.get("input_kind") != "raw_uint8"
                or inference.get("single_band_policy") != "repeat_three_channels"
                or any(dtype != "uint8" for dtype in image.dtypes)
                or len(config["bands"]) not in {1, 3}):
            raise NativeCandidateError("Native cache violates locked raw uint8 input/prompt/score/band contract")
        for key in ("external_window_hw", "internal_resize_hw"):
            value = inference.get(key)
            if not isinstance(value, list) or len(value) != 2 or any(type(v) is not int or v < 1 for v in value):
                raise NativeCandidateError(f"Native cache inference requires {key}")
        provenance = {
            "schema_version": SCHEMA_VERSION, "cache_path": str(path.resolve()),
            "state": state, "tile_id": tile_id,
            "model": {key: value for key, value in model.items() if not key.endswith("sha256")},
            "image": {key: value for key, value in metadata.items() if not key.endswith("sha256")},
            "dsm": {key: value for key, value in payload.get("dsm", {}).items() if not key.endswith("sha256")},
            "inference": inference, "pixel_contract": PIXEL_CONTRACT,
            "candidate_protocol_id": payload.get("candidate_protocol_id"),
            "producer": payload.get("producer"),
        }
        windows = payload.get("windows")
        if not isinstance(windows, list) or not windows:
            raise NativeCandidateError("Native cache requires explicit window records even for empty tiles")
        candidates, window_ids = [], set()
        total_instances, raw_instance_count, producer_rejections = 0, 0, 0
        archives = []
        for window in windows:
            window_id = window.get("window_id")
            if not isinstance(window_id, str) or not window_id or window_id in window_ids:
                raise NativeCandidateError("Native window IDs must be nonempty and unique within the tile")
            window_ids.add(window_id)
            window_state = _state(window, f"window {window_id}")
            px_window = window.get("pixel_window")
            if (not isinstance(px_window, list) or len(px_window) != 4
                    or any(type(v) is not int for v in px_window) or min(px_window[2:]) <= 0):
                raise NativeCandidateError(f"window {window_id} requires integer [x,y,width,height]")
            if any(actual > limit for actual, limit in zip(px_window[2:], inference["external_window_hw"][::-1])):
                raise NativeCandidateError("Native window width/height exceeds the locked external size")
            support = _polygon(window.get("valid_support"), "valid_support", allow_empty=True)
            if not support.equals(_current_support(image, px_window, config["bands"])):
                raise NativeCandidateError(f"window {window_id} valid_support differs from raw image validity")
            instances = window.get("instances")
            if not isinstance(instances, list) or bool(instances) != (window_state == "success"):
                raise NativeCandidateError(f"window {window_id} state disagrees with instance count")
            archive = _verify_archived_masks(window, path)
            if archive is not None:
                archives.append(archive)
            raw_instance_count += archive["raw_instance_count"] if archive is not None else len(instances)
            for rejection in window.get("producer_rejections", []):
                producer_rejections += 1
                append_audit(audit, stage="native_producer", reason=rejection.get("reason", "producer_rejected"),
                             source_tile=tile_id, window_id=window_id,
                             **{k: v for k, v in rejection.items() if k != "reason"})
            append_audit(audit, stage="native_cache", reason=window_state,
                         source_tile=tile_id, window_id=window_id, pixel_window=px_window,
                         instance_count=len(instances), valid_support_wkb=support.wkb_hex)
            native_ids = set()
            for instance in instances:
                native_id = instance.get("native_instance_id")
                if not isinstance(native_id, str) or not native_id or native_id in native_ids:
                    raise NativeCandidateError("Native instance IDs must be nonempty and unique within their window")
                native_ids.add(native_id)
                score = instance.get("score")
                if isinstance(score, bool) or not isinstance(score, (int, float)) or not np.isfinite(score) or not 0 <= score <= 1:
                    raise NativeCandidateError("Native instance score must be a finite probability")
                geom = _polygon(instance.get("pixel_geometry"), "pixel_geometry")
                if not box(0, 0, px_window[2], px_window[3]).covers(geom):
                    raise NativeCandidateError("Native instance polygon falls outside its local unresized window")
                # Historical cache metadata remains identity material so an
                # existing object's UID does not change. No file is hashed or
                # compared with that metadata. New caches use descriptive paths.
                if all(key in model for key in ("checkpoint_sha256", "source_sha256")) and "sha256" in metadata:
                    identity = [tile_id, window_id, native_id, model["checkpoint_sha256"],
                                model["source_sha256"], metadata["sha256"]]
                else:
                    identity = [tile_id, window_id, native_id, model.get("checkpoint_path"),
                                model.get("source_commit"), metadata.get("path")]
                uid = "SAM3_" + hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
                record = NativeCandidate(uid, tile_id, window_id, native_id, float(score),
                                         tuple(px_window), geom, support, provenance)
                total_instances += 1
                if score < config["confidence_threshold"]:
                    append_audit(audit, stage="native_support", reason="rejected_score", record=record,
                                 raw_pixel_geometry_wkb=geom.wkb_hex)
                elif not support.covers(geom):
                    append_audit(audit, stage="native_support", reason="rejected_invalid_image_support", record=record,
                                 raw_pixel_geometry_wkb=geom.wkb_hex,
                                 valid_area_fraction=float(geom.intersection(support).area / geom.area))
                else:
                    candidates.append(record)
                    append_audit(audit, stage="native_support", reason="accepted", record=record,
                                 raw_pixel_geometry_wkb=geom.wkb_hex, valid_area_fraction=1.0,
                                 **record.edge_diagnostics())
        if bool(total_instances) != (state == "success"):
            raise NativeCandidateError("Tile state disagrees with native instance count")
        provenance.update(native_instance_count=total_instances, supported_instance_count=len(candidates),
                          raw_native_mask_count=raw_instance_count,
                          producer_rejected_count=producer_rejections,
                          verified_mask_archives=archives, window_count=len(windows))
        return candidates, provenance
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        append_audit(audit, stage="native_cache", reason="failed", error=f"{type(exc).__name__}: {exc}")
        if isinstance(exc, NativeCandidateError):
            raise
        raise NativeCandidateError(f"Invalid native cache: {type(exc).__name__}: {exc}") from exc


def _projection_validity(geometry, original):
    if (geometry.is_empty or not geometry.is_valid or geometry.has_z
            or geometry.geom_type != original.geom_type
            or not np.isfinite(get_coordinates(geometry)).all()):
        return False, explain_validity(geometry)
    from .refinement import topology
    if topology(geometry) != topology(original):
        return False, "Component/hole topology differs from the native instance"
    return True, "Valid Geometry; original component/hole topology retained"


def _uniform_height_projection(record, image, target_crs, height):
    full_pixels = translate(record.pixel_geometry, xoff=record.pixel_window[0], yoff=record.pixel_window[1])
    with RPCTransformer(image.rpcs, RPC_HEIGHT=height) as inverse:
        def inverse_pixel(x, y, z=None):
            lon, lat = inverse.xy(y, x, offset="ul")
            if not np.isfinite([lon, lat]).all():
                raise NativeProjectionSupportError("Uniform-height RPC inverse returned nonfinite coordinates")
            return lon, lat
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", TransformWarning)
            geometry = project_geometry(transform(inverse_pixel, full_pixels), 4326, target_crs)
    valid, explanation = _projection_validity(geometry, record.pixel_geometry)
    if not valid:
        raise NativeProjectionSupportError(f"Uniform-height projection is unusable: {explanation}")
    return geometry, [str(w.message) for w in caught]


def _coherent_roof_projection(record, image, dsm, target_crs, median_height):
    """One fixed DSM roof-height estimate; whole-instance coherent mapping.

    This is a declared new common mapping policy, not ground make_valid or a
    claim of more accurate positioning. Both coarse and final DSM support are
    checked. Height is estimated once, with the existing q90/0.5 m convention.
    """
    settings = COHERENT_ROOF_SETTINGS
    coarse, coarse_warnings = _uniform_height_projection(record, image, target_crs, median_height)
    interior = coarse.buffer(-settings["erosion_m"])
    coarse_support = polygon_support(dsm, interior, source_crs=target_crs)
    values = polygon_values(dsm, interior, source_crs=target_crs)
    context = {"policy": "coherent_roof_fallback_v1", "initial_height_m": median_height,
               "initial_geometry_wkb": coarse.wkb_hex, "initial_support": coarse_support,
               "initial_finite_sample_count": len(values), "roof_quantile": settings["quantile"],
               "erosion_m": settings["erosion_m"], "height_estimation_rounds": 1,
               "height_source": "finite DSM samples in median-height coarse instance footprint",
               "coarse_transform_warnings": coarse_warnings}
    if (len(values) < settings["min_samples"]
            or coarse_support["valid_fraction"] < settings["min_valid_fraction"]
            or coarse_support["inside_raster_area_fraction"] < settings["min_valid_fraction"]):
        return None, {**context, "rejection_reason": "coherent_roof_insufficient_initial_dsm_support"}
    height = float(np.quantile(values, settings["quantile"]))
    if not np.isfinite(height):
        return None, {**context, "rejection_reason": "coherent_roof_nonfinite_height"}
    candidate, final_warnings = _uniform_height_projection(record, image, target_crs, height)
    final_interior = candidate.buffer(-settings["erosion_m"])
    final_support = polygon_support(dsm, final_interior, source_crs=target_crs)
    final_values = polygon_values(dsm, final_interior, source_crs=target_crs)
    context.update(height_m=height, final_geometry_wkb=candidate.wkb_hex,
                   final_support=final_support, final_finite_sample_count=len(final_values),
                   final_transform_warnings=final_warnings,
                   median_to_roof_centroid_shift_m=float(coarse.centroid.distance(candidate.centroid)))
    if (len(final_values) < settings["min_samples"]
            or final_support["valid_fraction"] < settings["min_valid_fraction"]
            or final_support["inside_raster_area_fraction"] < settings["min_valid_fraction"]):
        return None, {**context, "rejection_reason": "coherent_roof_insufficient_final_dsm_support"}
    return candidate, context


def _map_native_candidates(candidates, image, dsm, *, target_crs, audit=None, policy="reject_invalid"):
    """Keep valid DEM mappings; handle unusable instances under a declared policy.

    A candidate-level support rejection retains its UID and raw/failed geometry
    in the audit. Setup errors and unusable DSM data remain fatal. No ground
    polygon repair, component flattening or implicit discard is permitted.
    """
    audit = [] if audit is None else audit
    if policy not in {"reject_invalid", "coherent_roof_fallback_v1"}:
        raise NativeCandidateError("Unknown native_mapping_policy")
    sample = dsm.read(1, out_shape=(1, min(64, dsm.height), min(64, dsm.width)), masked=True).astype(float).filled(np.nan)
    finite = sample[np.isfinite(sample)]
    if not finite.size:
        append_audit(audit, stage="native_rpc", reason="failed", error="DSM has no finite fallback elevation")
        raise NativeCandidateError("DSM contains no finite elevation for native RPC inverse")
    if image.rpcs is None:
        append_audit(audit, stage="native_rpc", reason="failed", error="Image RPC metadata missing")
        raise NativeCandidateError("Native candidate mapping requires image RPC metadata")
    if not candidates:
        return [], []
    fallback_h = float(np.median(finite))
    geometries, attributes = [], []
    with RPCTransformer(image.rpcs, RPC_DEM=dsm.name, RPC_DEMINTERPOLATION="bilinear", RPC_DEM_APPLY_VDATUM_SHIFT=False) as inverse, RPCTransformer(image.rpcs, RPC_HEIGHT=fallback_h) as fallback:
        for record in candidates:
            fallback_vertices = 0
            mapped = None
            caught = []

            def inverse_pixel(x, y, z=None):
                nonlocal fallback_vertices
                lon, lat = inverse.xy(y, x, offset="ul")
                valid = np.isfinite(lon) & np.isfinite(lat)
                if not np.all(valid):
                    fb_lon, fb_lat = fallback.xy(y, x, offset="ul")
                    fallback_vertices += int(np.count_nonzero(~valid))
                    lon, lat = np.where(valid, lon, fb_lon), np.where(valid, lat, fb_lat)
                if not np.isfinite([lon, lat]).all():
                    raise NativeProjectionSupportError("RPC inverse remained nonfinite after vertex height fallback")
                return lon, lat

            full_pixels = translate(record.pixel_geometry, xoff=record.pixel_window[0], yoff=record.pixel_window[1])
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", TransformWarning)
                    mapped = project_geometry(transform(inverse_pixel, full_pixels), 4326, target_crs)
                valid, explanation = _projection_validity(mapped, record.pixel_geometry)
                if not valid:
                    raise NativeProjectionSupportError(explanation)
                mapping_status, coherent = "dem_valid", None
            except NativeProjectionSupportError as exc:
                from .refinement import topology
                failure = {"mapping_policy": policy, "failure_reason": str(exc),
                           "full_image_pixel_geometry_wkb": full_pixels.wkb_hex,
                           "raw_pixel_geometry_wkb": record.pixel_geometry.wkb_hex,
                           "failed_dem_ground_geometry_wkb": mapped.wkb_hex if mapped is not None else None,
                           "raw_topology": topology(record.pixel_geometry),
                           "failed_dem_topology": topology(mapped) if mapped is not None and not mapped.is_empty
                                                  and mapped.geom_type in {"Polygon", "MultiPolygon"} else None,
                           "fallback_vertices": fallback_vertices, "fallback_height_m": fallback_h,
                           "transform_warnings": [str(w.message) for w in caught], "target_crs": str(target_crs)}
                append_audit(audit, stage="native_rpc", reason="dem_mapping_unusable", record=record, **failure)
                coherent = None
                if policy == "coherent_roof_fallback_v1":
                    try:
                        mapped, coherent = _coherent_roof_projection(record, image, dsm, target_crs, fallback_h)
                    except NativeProjectionSupportError as fallback_error:
                        mapped, coherent = None, {"policy": policy, "rejection_reason": "coherent_roof_invalid_uniform_projection",
                                                  "error": str(fallback_error)}
                else:
                    mapped = None
                if mapped is None:
                    append_audit(audit, stage="native_rpc", reason="rejected_mapping_support", record=record,
                                 **failure, coherent_fallback=coherent)
                    continue
                mapping_status = "coherent_roof_fallback_v1"
                append_audit(audit, stage="native_rpc", reason="coherent_roof_fallback_accepted", record=record,
                             **failure, coherent_fallback=coherent,
                             mapped_original_geometry_wkb=mapped.wkb_hex)
            attrs = record.attributes()
            attrs.update(native_ground_geometry_wkb=mapped.wkb_hex,
                         rpc_mapping_status=mapping_status, rpc_mapping_policy=policy,
                         rpc_dsm_fallback_vertices=fallback_vertices,
                         rpc_dsm_fallback_height_m=fallback_h,
                         rpc_transform_warnings=sum(issubclass(w.category, TransformWarning) for w in caught))
            if coherent is not None:
                attrs.update(rpc_coherent_height_m=coherent["height_m"],
                             rpc_coherent_initial_height_m=coherent["initial_height_m"],
                             rpc_coherent_height_estimation_rounds=coherent["height_estimation_rounds"],
                             rpc_coherent_height_source=coherent["height_source"],
                             rpc_coherent_initial_finite_samples=coherent["initial_finite_sample_count"],
                             rpc_coherent_final_finite_samples=coherent["final_finite_sample_count"],
                             rpc_failed_dem_geometry_wkb=failure["failed_dem_ground_geometry_wkb"])
            geometries.append(mapped)
            attributes.append(attrs)
            append_audit(audit, stage="native_rpc", reason="mapped_with_height_fallback" if fallback_vertices else "mapped", record=record,
                         mapping_status=mapping_status, mapping_policy=policy,
                         full_image_pixel_geometry_wkb=full_pixels.wkb_hex,
                         mapped_original_geometry_wkb=mapped.wkb_hex,
                         fallback_vertices=fallback_vertices, fallback_height_m=fallback_h,
                         transform_warnings=attrs["rpc_transform_warnings"], target_crs=str(target_crs))
    return geometries, attributes


def map_native_candidates(candidates, image, dsm, *, target_crs, audit=None, policy="reject_invalid"):
    """Also record fatal projection setup/read errors before any candidate maps."""
    audit = [] if audit is None else audit
    try:
        return _map_native_candidates(candidates, image, dsm, target_crs=target_crs, audit=audit, policy=policy)
    except Exception as exc:
        if not audit or audit[-1].get("reason") != "failed":
            append_audit(audit, stage="native_rpc", reason="failed", error=f"{type(exc).__name__}: {exc}")
        if isinstance(exc, NativeCandidateError):
            raise
        raise NativeCandidateError(f"Native projection setup failed: {type(exc).__name__}: {exc}") from exc


def write_native_audit(directory, audit, provenance=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "native_candidate_audit.jsonl").open("w", encoding="utf8") as stream:
        for row in audit:
            stream.write(json.dumps(json_finite(row), ensure_ascii=False, allow_nan=False) + "\n")
    if provenance is not None:
        (directory / "native_candidate_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def json_finite(value):
    """NA diagnostics are JSON null, never nonstandard NaN tokens."""
    if isinstance(value, dict):
        return {str(k): json_finite(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_finite(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    return value


def _apply_candidate_whitelist(frame, *, config, source_tile, provenance, audit):
    """Apply a region owner/duplicate decision that precedes route-specific gates."""
    if not config.get("native_candidate_whitelist"):
        provenance["whitelist"] = {"applied": False, "pre_filter_count": len(frame),
                                   "retained_count": len(frame), "rejected_count": 0}
        return frame
    path = Path(config["native_candidate_whitelist"])
    try:
        manifest = json.loads(path.read_text(encoding="utf8"))
        if manifest.get("schema_version") != WHITELIST_SCHEMA_VERSION:
            raise NativeCandidateError(f"Native candidate whitelist requires schema_version={WHITELIST_SCHEMA_VERSION}")
        purpose, protocol = manifest.get("purpose"), manifest.get("selection_protocol")
        if not isinstance(purpose, str) or not purpose.strip() or not isinstance(protocol, dict) or not protocol:
            raise NativeCandidateError("Native whitelist must declare its purpose and selection_protocol")
        tiles = manifest.get("tiles")
        if not isinstance(tiles, dict) or source_tile not in tiles:
            raise NativeCandidateError("Native whitelist must explicitly cover the selected tile, including empty selections")
        selected = tiles[source_tile]
        if (not isinstance(selected, list) or any(not isinstance(uid, str) or not re.fullmatch(r"SAM3_[0-9a-f]{64}", uid) for uid in selected)
                or len(selected) != len(set(selected))):
            raise NativeCandidateError("Native whitelist requires unique stable candidate UIDs")
        selected_set, present = set(selected), set(frame.building_id.astype(str))
        if not selected_set <= present:
            raise NativeCandidateError("Native whitelist names candidates absent from the current shared input")
        for row in frame.itertuples():
            keep = str(row.building_id) in selected_set
            append_audit(audit, stage="native_candidate_whitelist",
                         reason="retained" if keep else "rejected_by_shared_region_lock",
                         building_id=str(row.building_id), candidate_uid=str(row.building_id),
                         native_instance_id=row.native_instance_id, source_tile=source_tile,
                         window_id=row.native_window_id, native_score=float(row.native_score),
                         raw_ground_geometry_wkb=row.geometry.wkb_hex)
        filtered = frame.loc[frame.building_id.astype(str).isin(selected_set)].copy()
        provenance["whitelist"] = {"applied": True, "path": str(path.resolve()),
                                   "schema_version": WHITELIST_SCHEMA_VERSION, "purpose": purpose,
                                   "selection_protocol": protocol, "pre_filter_count": len(frame),
                                   "retained_count": len(filtered), "rejected_count": len(frame) - len(filtered)}
        return filtered
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        append_audit(audit, stage="native_candidate_whitelist", reason="failed", error=f"{type(exc).__name__}: {exc}")
        if isinstance(exc, NativeCandidateError):
            raise
        raise NativeCandidateError(f"Invalid native candidate whitelist: {type(exc).__name__}: {exc}") from exc


def prepare_native_candidates(image, dsm, *, config, source_tile, target_crs, audit=None):
    """Shared input for standalone, zero-overlap fusion and GAMOF routes.

    Cross-window suppression is score ordered and records the retained UID.
    Same-window native instances remain separate. Suppression never unions or
    alters a survivor geometry.
    """
    import geopandas as gpd

    audit = [] if audit is None else audit
    records, provenance = load_native_cache(image, dsm, config=config, source_tile=source_tile, audit=audit)
    mapping_input_count = len(records)
    mapping_policy = config.get("native_mapping_policy", "reject_invalid")
    geometries, attrs = map_native_candidates(records, image, dsm, target_crs=target_crs, audit=audit,
                                             policy=mapping_policy)
    # A projection support rejection must not shift another instance's UID,
    # score, raw geometry or window identity onto a surviving mapped polygon.
    source_records = {record.uid: record for record in records}
    records = [source_records[item["candidate_uid"]] for item in attrs]
    mapping_rejected = mapping_input_count - len(records)
    if provenance["state"] == "empty":
        common_state = "empty_native_prediction"
    elif not mapping_input_count:
        common_state = "no_image_supported_candidates"
    elif not records:
        common_state = "no_mappable_candidates_after_failures"
    elif mapping_rejected:
        common_state = "partial_mapping_rejections"
    else:
        common_state = "success"
    provenance["common_state"] = common_state
    iou_min = config.get("native_dedup_iou", .5)
    containment_min = config.get("native_dedup_containment", .9)
    order = sorted(range(len(records)), key=lambda i: (-records[i].score, records[i].uid))
    kept = []
    for index in order:
        record, geom = records[index], geometries[index]
        duplicate = None
        for previous in kept:
            # A producer's own native instances are the declared object unit.
            if record.window_id == records[previous].window_id:
                continue
            other = geometries[previous]
            if not geom.intersects(other):
                continue
            overlap = geom.intersection(other).area
            iou = overlap / (geom.area + other.area - overlap)
            containment = overlap / min(geom.area, other.area)
            if overlap > 0 and (iou >= iou_min or containment >= containment_min):
                duplicate = (previous, iou, containment)
                break
        if duplicate is not None:
            previous, iou, containment = duplicate
            retained_area_ratio = float(geometries[previous].area / geom.area)
            possible_truncated_survivor = bool(
                attrs[previous]["native_touches_window_edge"] and not attrs[index]["native_touches_window_edge"]
                or retained_area_ratio < .8
            )
            append_audit(audit, stage="native_window_dedup", reason="suppressed", record=record,
                         retained_candidate_uid=records[previous].uid,
                         raw_ground_geometry_wkb=geom.wkb_hex, iou=float(iou), containment=float(containment),
                         suppressed_area_m2=float(geom.area), retained_area_m2=float(geometries[previous].area),
                         retained_to_suppressed_area_ratio=retained_area_ratio,
                         retained_native_score=records[previous].score,
                         suppressed_touches_window_edge=attrs[index]["native_touches_window_edge"],
                         retained_touches_window_edge=attrs[previous]["native_touches_window_edge"],
                         possible_truncated_survivor=possible_truncated_survivor)
        else:
            kept.append(index)
            append_audit(audit, stage="native_window_dedup", reason="retained", record=record,
                         raw_ground_geometry_wkb=geom.wkb_hex, **record.edge_diagnostics())
    rows = [{**attrs[i], "building_id": records[i].uid, "source": "DL", "geometry": geometries[i]} for i in kept]
    frame = (gpd.GeoDataFrame(rows, geometry="geometry", crs=target_crs) if rows else
             gpd.GeoDataFrame({"building_id": [], "candidate_uid": [], "source": [], "geometry": []}, geometry="geometry", crs=target_crs))
    window_dedup_count = len(frame)
    frame = _apply_candidate_whitelist(frame, config=config, source_tile=source_tile,
                                      provenance=provenance, audit=audit)
    provenance.update(
        common_candidate_count=len(frame),
        window_dedup={"policy": "different_windows_score_ordered_iou_or_containment",
                      "iou_min": iou_min, "containment_min": containment_min,
                      "same_window_instances": "retained", "geometry_change": "none",
                      "retained_count_before_region_lock": window_dedup_count,
                      "edge_touching_input_count": sum(item["native_touches_window_edge"] for item in attrs),
                      "possible_truncated_survivor_count": sum(
                          row.get("possible_truncated_survivor", False) for row in audit
                          if row.get("stage") == "native_window_dedup" and row.get("reason") == "suppressed")},
        mapping={"target_crs": str(target_crs), "pixel_inverse_offset": "ul",
                 "dsm_interpolation": "bilinear", "dsm_vertical_datum_shift": False,
                 "fallback_elevation": "finite_downsampled_dsm_median",
                 "policy": mapping_policy, "input_candidate_count": mapping_input_count,
                 "mapped_candidate_count": len(records), "rejected_candidate_count": mapping_rejected,
                 "dem_unusable_count": sum(row.get("stage") == "native_rpc" and row.get("reason") == "dem_mapping_unusable" for row in audit),
                 "coherent_roof_fallback_accepted_count": sum(item.get("rpc_mapping_status") == "coherent_roof_fallback_v1" for item in attrs),
                 "coherent_roof_settings": COHERENT_ROOF_SETTINGS if mapping_policy == "coherent_roof_fallback_v1" else None,
                 "ground_topology_repair": "forbidden"},
    )
    return frame, provenance
