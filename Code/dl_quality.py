"""Metric, reference-only quality gates for newly inferred buildings."""

import hashlib
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from .geometry import metric_crs
from .raster import polygon_support, polygon_values
from .refinement import topology

DEFAULTS = {
    "enabled": True,
    "screening_enabled": True,
    "smoothing_enabled": True,
    "min_area_m2": 30.0,
    "max_area_m2": 2000.0,
    "erosion_m": 0.5,
    "min_samples": 4,
    "min_valid_fraction": 0.8,
    "max_roof_variance_m2": 100.0,
    "shape_distance": 6.0,
    "min_reference_count": 20,
    "smoothing_m": 0.5,
    "max_area_change": 0.1,
    "partition_overlap_enabled": False,
    "partition_containment_min": .9,
    "partition_area_ratio_max": .5,
}


def quality_config(config):
    if not isinstance(config, dict) or set(config) - set(DEFAULTS):
        raise ValueError("Unknown DL quality-filter options")
    opts = dict(DEFAULTS, **config)
    boolean_options = {"enabled", "partition_overlap_enabled", "screening_enabled", "smoothing_enabled"}
    if any(type(opts[key]) is not bool for key in boolean_options):
        raise ValueError("DL quality switches must be boolean")
    for key, value in opts.items():
        if key not in boolean_options and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"Invalid DL quality option: {key}")
    if (
        opts["max_area_m2"] <= opts["min_area_m2"]
        or opts["min_valid_fraction"] > 1
        or opts["max_area_change"] > 1
    ):
        raise ValueError("Invalid DL quality bounds")
    for key in ("min_samples", "min_reference_count"):
        if type(opts[key]) is not int:
            raise ValueError(f"{key} must be integer")
    return opts


def shape_features(geometry):
    hull = geometry.convex_hull
    return np.array(
        [
            4 * np.pi * geometry.area / geometry.length**2,
            geometry.area / hull.area,
            hull.length / geometry.length,
        ]
    )


def smooth_candidate(geometry, *, tolerance_m, max_area_change):
    """Remove raster stair steps, retaining parts/holes and limiting displacement.

    This is boundary simplification, not directional/orthogonal regularization.
    Back off the tolerance when small features would lose too much area.
    """
    for tolerance in (tolerance_m, tolerance_m / 2, tolerance_m / 4):
        candidate = geometry.simplify(tolerance, preserve_topology=True)
        if (
            not candidate.is_empty
            and candidate.is_valid
            and topology(candidate) == topology(geometry)
            and abs(candidate.area - geometry.area) / geometry.area <= max_area_change
            and geometry.hausdorff_distance(candidate) <= tolerance_m
        ):
            return candidate
    return geometry


def filter_candidates(
    geometries, buildings, dsm, *, config, diagnostics=None, candidate_diagnostics=None
):
    """No labels: learn shape support from existing OSM and check roof variance.

    Nearest-reference distance preserves multiple regional shape families.
    DSM consistency is population variance about the roof mean (m²).
    All finite interior samples contribute; no quantile spread or plane detrending.
    Geometry changes retain topology and obey area/displacement limits.
    """
    opts = quality_config(config)
    if not opts["enabled"]:
        if candidate_diagnostics is not None:
            candidate_diagnostics.extend(
                {
                    "building_id": f"DL_CAND_{index:05d}",
                    "stage": "dl_quality",
                    "candidate_index": index,
                    "reason": "quality_filter_disabled",
                    "area_m2": float(geometry.area),
                }
                for index, geometry in enumerate(geometries)
            )
        return list(geometries)
    metric_crs(buildings.crs)
    if not opts["screening_enabled"]:
        # Keep the geometric initialization independently of quality decisions.
        # Common image support and the later zero-overlap fusion remain active.
        accepted = []
        for index, geometry in enumerate(geometries):
            smooth = smooth_candidate(
                geometry, tolerance_m=opts["smoothing_m"], max_area_change=opts["max_area_change"]
            ) if opts["smoothing_enabled"] else geometry
            smoothed = bool(not smooth.equals(geometry))
            if candidate_diagnostics is not None:
                candidate_diagnostics.append({
                    "building_id": "DL_" + hashlib.sha256(smooth.normalize().wkb).hexdigest(),
                    "stage": "dl_quality", "candidate_index": index,
                    "reason": "screening_disabled_smoothed" if smoothed else "screening_disabled",
                    "geometry_wkb": smooth.wkb_hex, "raw_geometry_wkb": geometry.wkb_hex,
                    "area_m2": float(geometry.area), "smoothed_area_m2": float(smooth.area),
                    "smoothed": smoothed, "screening_enabled": False,
                    "smoothing_enabled": opts["smoothing_enabled"],
                })
            accepted.append(smooth)
        if diagnostics is not None:
            diagnostics.update(dl_quality_rejected={}, dl_quality_accepted=len(accepted),
                               dl_quality_smoothed=sum(not a.equals(b) for a, b in zip(accepted, geometries)),
                               dl_quality_screening_enabled=False,
                               dl_quality_smoothing_enabled=opts["smoothing_enabled"])
        return accepted
    reference = (
        buildings.loc[buildings.source != "DL"] if "source" in buildings else buildings
    )
    ref = [
        g for g in reference.geometry if g.is_valid and not g.is_empty and g.area > 0
    ]
    tree = None
    if len(ref) >= opts["min_reference_count"]:
        features = np.array(
            [
                shape_features(
                    smooth_candidate(
                        g,
                        tolerance_m=opts["smoothing_m"],
                        max_area_change=opts["max_area_change"],
                    )
                )
                for g in ref
            ]
        )
        scale = np.maximum(
            1.4826 * np.median(abs(features - np.median(features, axis=0)), axis=0),
            0.05,
        )
        tree = cKDTree(features / scale)
    accepted, counts = [], Counter()
    smoothed_count = 0
    spatial_index = buildings.sindex

    def candidate_uid(geometry):
        return "DL_" + hashlib.sha256(geometry.normalize().wkb).hexdigest()

    def record(index, geometry, reason, **extra):
        if candidate_diagnostics is not None:
            item = {
                "building_id": candidate_uid(geometry),
                "candidate_uid": candidate_uid(geometry),
                "geometry_wkb": geometry.wkb_hex,
                "stage": "dl_quality",
                "candidate_index": index,
                "reason": reason,
                "area_m2": float(geometry.area),
            }
            item.update(extra)
            candidate_diagnostics.append(item)

    for index, geometry in enumerate(geometries):
        # Preserve the original positive-area exclusion before moving boundaries.
        from .fusion_policy import can_partition
        if any(
            geometry.intersection(buildings.geometry.iloc[i]).area > 0
            and not (opts['partition_overlap_enabled'] and can_partition(geometry, buildings.geometry.iloc[i], opts['partition_containment_min'], opts['partition_area_ratio_max']))
            for i in spatial_index.query(geometry, predicate="intersects")
        ):
            counts["existing_overlap"] += 1
            record(index, geometry, "existing_overlap")
            continue
        if not opts["min_area_m2"] <= geometry.area <= opts["max_area_m2"]:
            counts["area"] += 1
            record(index, geometry, "area")
            continue
        interior = geometry.buffer(-opts["erosion_m"])
        support = polygon_support(dsm, interior, source_crs=buildings.crs)
        values = polygon_values(dsm, interior, source_crs=buildings.crs)
        if (
            len(values) < opts["min_samples"]
            or support["valid_fraction"] < opts["min_valid_fraction"]
            or support["inside_raster_area_fraction"] < opts["min_valid_fraction"]
        ):
            counts["dsm_support"] += 1
            record(
                index,
                geometry,
                "dsm_support",
                dsm_valid_fraction=float(support["valid_fraction"]),
                dsm_inside_raster_area_fraction=float(
                    support["inside_raster_area_fraction"]
                ),
                dsm_sample_count=int(len(values)),
            )
            continue
        roof_variance = float(np.var(values, ddof=0))
        if roof_variance > opts["max_roof_variance_m2"]:
            counts["roof_variance"] += 1
            record(index, geometry, "roof_variance", roof_variance_m2=roof_variance)
            continue
        smooth = smooth_candidate(
            geometry,
            tolerance_m=opts["smoothing_m"],
            max_area_change=opts["max_area_change"],
        ) if opts["smoothing_enabled"] else geometry
        shape_distance = (
            float(tree.query(shape_features(smooth) / scale)[0] / np.sqrt(3))
            if tree is not None
            else np.nan
        )
        if tree is not None and shape_distance > opts["shape_distance"]:
            counts["shape"] += 1
            record(index, geometry, "shape", shape_distance=shape_distance)
            continue
        if not opts["min_area_m2"] <= smooth.area <= opts["max_area_m2"]:
            counts["smoothed_area"] += 1
            record(
                index, geometry, "smoothed_area", smoothed_area_m2=float(smooth.area)
            )
            continue
        # Do not let smoothing create an overlap that bypasses the shape gate.
        if any(
            smooth.intersection(buildings.geometry.iloc[i]).area > 0
            and not (opts['partition_overlap_enabled'] and can_partition(smooth, buildings.geometry.iloc[i], opts['partition_containment_min'], opts['partition_area_ratio_max']))
            for i in spatial_index.query(smooth, predicate="intersects")
        ):
            counts["smoothed_overlap"] += 1
            record(index, geometry, "smoothed_overlap")
            continue
        smoothed = bool(not smooth.equals(geometry))
        smoothed_count += int(smoothed)
        record(
            index,
            smooth,
            "accepted_smoothed" if smoothed else "accepted",
            smoothed=smoothed,
            dsm_valid_fraction=float(support["valid_fraction"]),
            dsm_inside_raster_area_fraction=float(
                support["inside_raster_area_fraction"]
            ),
            dsm_sample_count=int(len(values)),
            roof_variance_m2=roof_variance,
            shape_distance=shape_distance,
            smoothed_area_m2=float(smooth.area),
            screening_enabled=True,
            smoothing_enabled=opts["smoothing_enabled"],
        )
        accepted.append(smooth)
    if diagnostics is not None:
        diagnostics.update(
            dl_quality_rejected=dict(counts),
            dl_quality_accepted=len(accepted),
            dl_quality_smoothed=smoothed_count,
            dl_quality_roof_variance_limit_m2=opts["max_roof_variance_m2"],
            dl_quality_reference_count=len(ref),
            dl_quality_screening_enabled=True,
            dl_quality_smoothing_enabled=opts["smoothing_enabled"],
        )
    return accepted
