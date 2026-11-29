"""Forward RPC00B evaluation in float64, with GDAL pixel-corner convention.

Term order and even/odd summation follow GDAL's RPC evaluator:
https://github.com/OSGeo/gdal/blob/master/alg/gdal_rpc.cpp
Only the no-DEM, explicitly supplied absolute-height path uses this kernel.
"""
import numpy as np
from numba import njit


@njit(cache=True, nogil=True, error_model='numpy')
def forward_rpc(points, offsets, scales, coefficients):
    out = np.full((len(points), 2), np.nan)
    for i in range(len(points)):
        lon, lat, height = points[i]
        if not (np.isfinite(lon) and np.isfinite(lat) and np.isfinite(height)):
            continue
        delta = lon - offsets[0]
        if delta < -270:
            delta += 360
        elif delta > 270:
            delta -= 360
        x, y, z = delta/scales[0], (lat-offsets[1])/scales[1], (height-offsets[2])/scales[2]
        terms = (1., x, y, z, x*y, x*z, y*z, x*x, y*y, z*z,
                 x*y*z, x*x*x, x*y*y, x*z*z, x*x*y, y*y*y,
                 y*z*z, x*x*z, y*y*z, z*z*z)
        values = np.empty(4)
        for j in range(4):
            even, odd = 0., 0.
            for k in range(0, 20, 2):
                even += terms[k]*coefficients[j, k]
                odd += terms[k+1]*coefficients[j, k+1]
            values[j] = even + odd
        out[i, 0] = values[0]/values[1]*scales[3]+offsets[3]+0.5
        out[i, 1] = values[2]/values[3]*scales[4]+offsets[4]+0.5
    return out


def rpc_projector(metadata):
    offsets = np.array([metadata.long_off, metadata.lat_off, metadata.height_off,
                        metadata.samp_off, metadata.line_off])
    scales = np.array([metadata.long_scale, metadata.lat_scale, metadata.height_scale,
                       metadata.samp_scale, metadata.line_scale])
    coefficients = np.array([metadata.samp_num_coeff, metadata.samp_den_coeff,
                             metadata.line_num_coeff, metadata.line_den_coeff])
    def project(points):
        return forward_rpc(np.asarray(points, dtype=float).reshape(-1, 3),
                           offsets, scales, coefficients)
    return project
