"""Synthetic end-to-end smoke test: registration -> refinement -> evaluation.

Uses only generated rasters and polygons (no licence-restricted data, no SAM 3 weights).
A 30 m x 24 m flat-roofed building (20 m high) is rendered into a synthetic DSM and image;
the OSM prior is the same footprint displaced by (+3 m, -2 m). GAMOF's rigid registration
and contour refinement are run with the public code and the result is scored with the
public evaluator. The parameters below are a smoke-test setting, not the paper's locked
configuration.

Run:  python -m unittest tests.test_public_smoke
"""
import copy
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Code.alignment import align_buildings  # noqa: E402
from Code.evaluation import evaluate  # noqa: E402
from Code.pipeline import image_gradient  # noqa: E402
from Code.reconstruction import estimate_roofs_checked  # noqa: E402
from Code.refinement import refine_buildings  # noqa: E402

CRS = 'EPSG:32650'
X0, Y0, RES, SIZE = 500000.0, 3000120.0, 0.5, 240  # 120 m x 120 m at 0.5 m
TRUE = box(500045.0, 3000048.0, 500075.0, 3000072.0)
SHIFT = (3.0, -2.0)

ALIGNMENT = {
    'enabled': True, 'coarse_offsets_m': [-9, -6, -3, 0, 3, 6, 9], 'boundary_spacing_m': 1,
    'interior_spacing_m': 1, 'dispersion': 'std', 'gradient_weight': 1.0, 'height_weight': 20.0,
    'step_m': 1, 'levels': 2, 'beam_width': 12, 'decay': 0.3, 'workers': 1, 'backend': 'thread',
    'rotation_step_deg': 1.0, 'rotation_range_deg': 5.0, 'use_consensus': False,
    'safe_update_enabled': False, 'confidence_enabled': False,
}
ACM = {
    'enabled': True, 'method': 'spf_orientation', 'drlse_alpha': 1.0, 'mu': 0.035, 'alpha_spf': 1.32,
    'lambda_len': 0.4, 'dt': 1.0, 'epsilon': 1.5, 'finsler_weight': 0.8, 'max_iter': 60, 'iou_high': 0.75,
    'iou_low': 0.5, 'padding_px': 30, 'gaussian_kernel': 9, 'gaussian_sigma': 2.0, 'gradient_scale': 15.0,
    'spf_epsilon': 1e-05, 'spf_power': 0.5, 'advection_gain': 1.25, 'workers': 1, 'backend': 'thread',
    'tile_size_m': 512, 'neighbor_halo_m': 5, 'overlap_tolerance_m2': 0.25, 'regularization_enabled': True,
    'regularization_tolerance_m': 0.75, 'regularization_angle_tolerance_deg': 20,
    'regularization_max_vertex_shift_m': 2, 'regularization_max_area_change': 0.15,
    'guarded_refinement_enabled': True, 'guarded_refinement_existing_only': True,
    'refinement_evidence_min_gain': 0.0, 'refinement_evidence_max_loss': 0.0,
    'preserve_existing_on_rejection': True, 'existing_support_fallback_enabled': True,
    'regularization_complexity_guard_enabled': False, 'regularization_method': 'legacy',
    'layered_osm_fallback_enabled': False,
}
EVALUATION = {'matching_iou': 0.5, 'boundary_spacing_m': 0.5, 'prediction_id_field': 'building_id',
              'truth_id_field': 'building_id', 'deduplicate': 'exact', 'bootstrap_samples': 0}


def write_rasters(folder):
    rows, cols = np.mgrid[0:SIZE, 0:SIZE]
    x = X0 + (cols + 0.5) * RES
    y = Y0 - (rows + 0.5) * RES
    inside = (x >= TRUE.bounds[0]) & (x <= TRUE.bounds[2]) & (y >= TRUE.bounds[1]) & (y <= TRUE.bounds[3])
    rng = np.random.default_rng(20261128)
    dsm = np.where(inside, 20.0, 0.0) + rng.normal(0, 0.05, inside.shape)
    image = np.where(inside, 200, 60).astype('uint8')
    profile = dict(driver='GTiff', width=SIZE, height=SIZE, count=1, crs=CRS, transform=from_origin(X0, Y0, RES, RES))
    with rasterio.open(folder / 'dsm.tif', 'w', dtype='float32', **profile) as target:
        target.write(dsm.astype('float32'), 1)
    with rasterio.open(folder / 'image.tif', 'w', dtype='uint8', **profile) as target:
        target.write(image, 1)


def project(xy, z):
    """Nadir 'sensor': ground metres to image pixel (column, row), height ignored."""
    xy = np.asarray(xy, dtype=float)
    return np.column_stack(((xy[:, 0] - X0) / RES, (Y0 - xy[:, 1]) / RES))


def iou(a, b):
    return a.intersection(b).area / a.union(b).area


class PublicSmokeTest(unittest.TestCase):
    def test_registration_refinement_evaluation(self):
        warnings.filterwarnings('ignore')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_rasters(folder)
            prior = gpd.GeoDataFrame({'building_id': ['OSM_000001'], 'source': ['OSM']},
                                     geometry=[box(*(np.add(TRUE.bounds, [*SHIFT, *SHIFT])))], crs=CRS)
            truth = gpd.GeoDataFrame({'building_id': ['REF_000001']}, geometry=[TRUE], crs=CRS)
            with rasterio.open(folder / 'dsm.tif') as dsm, rasterio.open(folder / 'image.tif') as image:
                gradient = image_gradient(image, {'bands': [1], 'stretch_percentiles': [0, 100]})
                roofs, _ = estimate_roofs_checked(prior, dsm, quantile=0.9, erosion_m=0.5)
                self.assertAlmostEqual(float(roofs.roof_z.iloc[0]), 20.0, delta=0.5)
                registered = align_buildings(roofs, dsm, gradient, project, config=copy.deepcopy(ALIGNMENT))
                registered_roofs, _ = estimate_roofs_checked(registered, dsm, quantile=0.9, erosion_m=0.5,
                                                             previous=roofs)
                refined = refine_buildings(registered_roofs, dsm, gradient, project, config=copy.deepcopy(ACM))
            before = iou(prior.geometry.iloc[0], TRUE)
            after_registration = iou(registered.geometry.iloc[0], TRUE)
            after_refinement = iou(refined.geometry.iloc[0], TRUE)
            self.assertLess(before, 0.75)
            self.assertGreater(after_registration, 0.9, 'registration should recover the 3.6 m displacement')
            self.assertGreater(after_refinement, 0.9)
            self.assertEqual(refined.building_id.tolist(), ['OSM_000001'])

            raw, _ = evaluate(prior[['building_id', 'geometry']], truth, crs=CRS, config=EVALUATION)
            metrics, instances = evaluate(refined[['building_id', 'geometry']], truth, crs=CRS, config=EVALUATION)
            self.assertEqual((metrics['n_gt'], metrics['n_matched'], metrics['n_fp'], metrics['n_fn']), (1, 1, 0, 0))
            self.assertGreater(metrics['area_f1'], raw['area_f1'])
            self.assertGreater(metrics['area_f1'], 0.95)
            self.assertEqual(metrics['object_f1'], 1.0)
            self.assertEqual(len(instances), 1)
            print(f'\nsmoke IoU: prior {before:.3f} -> registered {after_registration:.3f} '
                  f'-> refined {after_refinement:.3f}; area F1 {raw["area_f1"]:.3f} -> {metrics["area_f1"]:.3f}')


if __name__ == '__main__':
    unittest.main()
