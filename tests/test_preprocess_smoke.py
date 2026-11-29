"""Synthetic smoke test for preprocess/: build 400 m tiles from an RPC image, a DSM, OSM and an ROI.

All inputs are generated (a linear RPC model over a 0.5 m synthetic scene), so no
licence-restricted data is needed.  Run:  python -m unittest tests.test_preprocess_smoke
"""
import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.rpc import RPC
from rasterio.transform import from_origin
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preprocess.preprocessing import build_dataset  # noqa: E402

CRS = 'EPSG:32650'
X0, Y0 = 500000.0, 3000000.0          # lower-left of the ROI
ROI = box(X0, Y0, X0 + 800.0, Y0 + 400.0)
PAD = 120.0                            # raster margin around the ROI
RES = 0.5


def linear_rpc(bounds_ll, width, height):
    lon0, lat0, lon1, lat1 = bounds_ll
    zeros = [0.0] * 20
    one = [1.0] + [0.0] * 19
    samp_num, line_num = zeros.copy(), zeros.copy()
    samp_num[1] = 1.0          # sample grows with longitude
    line_num[2] = -1.0         # line grows southwards
    return RPC(height_off=0.0, height_scale=100.0,
               lat_off=(lat0 + lat1) / 2, lat_scale=(lat1 - lat0) / 2,
               long_off=(lon0 + lon1) / 2, long_scale=(lon1 - lon0) / 2,
               line_off=height / 2, line_scale=height / 2, samp_off=width / 2, samp_scale=width / 2,
               line_num_coeff=line_num, line_den_coeff=one, samp_num_coeff=samp_num, samp_den_coeff=one)


def write_inputs(folder):
    x0, y0, x1, y1 = X0 - PAD, Y0 - PAD, X0 + 800 + PAD, Y0 + 400 + PAD
    width, height = int((x1 - x0) / RES), int((y1 - y0) / RES)
    to_ll = Transformer.from_crs(CRS, 4326, always_xy=True)
    lon, lat = to_ll.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    bounds_ll = (min(lon), min(lat), max(lon), max(lat))
    buildings = [box(X0 + 50 + 90 * i, Y0 + 60 + 120 * j, X0 + 80 + 90 * i, Y0 + 85 + 120 * j)
                 for i in range(8) for j in range(3)]
    rows, cols = np.mgrid[0:height, 0:width]
    gx, gy = x0 + (cols + .5) * RES, y1 - (rows + .5) * RES
    inside = np.zeros((height, width), bool)
    for geometry in buildings:
        a, b, c, d = geometry.bounds
        inside |= (gx >= a) & (gx <= c) & (gy >= b) & (gy <= d)
    with rasterio.open(folder / 'dsm.tif', 'w', driver='GTiff', width=width, height=height, count=1,
                       dtype='float32', crs=CRS, transform=from_origin(x0, y1, RES, RES)) as target:
        target.write(np.where(inside, 18.0, 2.0).astype('float32'), 1)
    image = (np.where(inside, 210, 70) + (cols % 7)).astype('uint16')
    with rasterio.open(folder / 'image.tif', 'w', driver='GTiff', width=width, height=height, count=1,
                       dtype='uint16', rpcs=linear_rpc(bounds_ll, width, height)) as target:
        target.write(image, 1)
    gpd.GeoDataFrame({'building': ['yes'] * len(buildings)}, geometry=buildings, crs=CRS).to_file(
        folder / 'osm.gpkg', driver='GPKG')
    gpd.GeoDataFrame({'name': ['roi']}, geometry=[ROI], crs=CRS).to_file(folder / 'roi.gpkg', driver='GPKG')
    return len(buildings)


class PreprocessSmokeTest(unittest.TestCase):
    def test_build_tiles(self):
        warnings.filterwarnings('ignore')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            n_buildings = write_inputs(folder)
            region = {'name': 'Synthetic', 'prefix': 'sy', 'crs': CRS, 'image': str(folder / 'image.tif'),
                      'dsm': str(folder / 'dsm.tif'), 'osm': str(folder / 'osm.gpkg'),
                      'roi': str(folder / 'roi.gpkg'), 'bands': [1], 'dev_fraction': 0.5}
            output = folder / 'dataset'
            manifest = build_dataset(output, [region])
            self.assertTrue(manifest['formal_eligible'], manifest)
            self.assertEqual(manifest['regions']['Synthetic']['n_tiles'], 2)
            self.assertEqual(manifest['regions']['Synthetic']['n_osm_master'], n_buildings)
            metadata = pd.read_csv(output / 'metadata.csv')
            self.assertEqual(sorted(metadata.split), ['synthetic_dev', 'synthetic_test'])
            self.assertEqual(set(metadata.source_image), {'image.tif'})
            self.assertFalse((output / 'truth').exists())
            for row in metadata.itertuples():
                tile = output / row.dataset_path
                for name in ('image.tif', 'dsm.tif', 'osm.gpkg', 'ownership.gpkg', 'coverage.gpkg',
                             'processing_extent.gpkg', 'tile_metadata.json'):
                    self.assertTrue((tile / name).is_file(), tile / name)
                meta = json.loads((tile / 'tile_metadata.json').read_text(encoding='utf8'))
                self.assertEqual(meta['rpc_finite_projection_rate'], 1.0)
                self.assertGreater(meta['image_valid_ground_ratio'], 0.99)
                with rasterio.open(tile / 'image.tif') as image:
                    self.assertGreater(image.width, 900)
            osm = gpd.read_file(output / 'regions/Synthetic/osm_master.gpkg')
            self.assertEqual(int(osm.is_owner.sum()), n_buildings)


if __name__ == '__main__':
    unittest.main()
