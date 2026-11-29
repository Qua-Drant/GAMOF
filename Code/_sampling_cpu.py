"""Bounded-memory translated DSM sampling, preserving containing-pixel semantics."""
import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def translated_heights(points, offsets, data, affine, c0, r0):
    out = np.full((len(offsets), len(points)), np.nan)
    a, b, c, d, e, f = affine
    for i in range(len(offsets)):
        for j in range(len(points)):
            x = points[j, 0] + offsets[i, 0]
            y = points[j, 1] + offsets[i, 1]
            col, row = a*x+b*y+c, d*x+e*y+f
            if (np.isfinite(col) and np.isfinite(row)
                    and c0 <= col < c0+data.shape[1]
                    and r0 <= row < r0+data.shape[0]):
                value = data[int(np.floor(row))-r0, int(np.floor(col))-c0]
                if np.isfinite(value):
                    out[i, j] = value
    return out


@njit(cache=True, nogil=True)
def candidate_energies(pixels, heights, gradient, reference_support,
                       gradient_weight, height_weight, use_std):
    """Same support gates and population statistics as alignment.energy."""
    if heights.shape[1] != len(reference_support):
        raise ValueError('Reference support must retain point correspondence')
    scores = np.full(len(pixels), -np.inf)
    for i in range(len(pixels)):
        total, count, lost = 0., 0, False
        for j in range(heights.shape[1]):
            z = heights[i, j]
            if np.isfinite(z):
                total += z
                count += 1
            elif reference_support[j]:
                lost = True
        if lost or count < 4:
            continue
        mean = total/count
        variance = 0.
        for j in range(heights.shape[1]):
            z = heights[i, j]
            if np.isfinite(z):
                variance += (z-mean)**2
        penalty = variance/count
        if use_std:
            penalty = np.sqrt(penalty)
        gtotal, gcount = 0., 0
        for j in range(pixels.shape[1]):
            col, row = pixels[i, j]
            if (np.isfinite(col) and np.isfinite(row) and 0 <= col < gradient.shape[1]
                    and 0 <= row < gradient.shape[0]):
                value = gradient[int(np.floor(row)), int(np.floor(col))]
                if np.isfinite(value):
                    gtotal += value
                    gcount += 1
        if gcount:
            scores[i] = gradient_weight*(gtotal/gcount)-height_weight*penalty
    return scores
