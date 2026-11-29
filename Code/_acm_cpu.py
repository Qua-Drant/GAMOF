"""Compiled float64 SPF stencil; no fastmath or change to iteration policy."""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _dx(a, y, x):
    if x == 0:
        return a[y, 1] - a[y, 0]
    if x == a.shape[1] - 1:
        return a[y, x] - a[y, x - 1]
    return (a[y, x + 1] - a[y, x - 1]) / 2


@njit(cache=True, nogil=True)
def _dy(a, y, x):
    if y == 0:
        return a[1, x] - a[0, x]
    if y == a.shape[0] - 1:
        return a[y, x] - a[y - 1, x]
    return (a[y + 1, x] - a[y - 1, x]) / 2


@njit(cache=True, nogil=True)
def evolve_spf(phi, g, gx, gy, spf, theta0, iterations, dt, mu,
               lambda_len, finsler_weight, epsilon, advection_gain, alpha_spf):
    phi = phi.copy()
    ny = np.empty_like(phi)
    nx = np.empty_like(phi)
    angles = np.empty_like(phi)
    updated = np.empty_like(phi)
    h, w = phi.shape
    for _ in range(iterations):
        for y in range(h):
            for x in range(w):
                px, py = _dx(phi, y, x), _dy(phi, y, x)
                norm = np.sqrt(px**2 + py**2 + 1e-10)
                nx[y, x], ny[y, x] = px / norm, py / norm
                angles[y, x] = np.arctan2(py, px)
        for y in range(h):
            for x in range(w):
                v = phi[y, x]
                curvature = _dx(nx, y, x) + _dy(ny, y, x)
                # scipy.ndimage.laplace uses reflected boundaries and sums
                # axis 0, then axis 1, including one-sided edge differences.
                lap = (phi[max(0, y-1), x] - 2*v + phi[min(h-1, y+1), x])
                lap += phi[y, max(0, x-1)] - 2*v + phi[y, min(w-1, x+1)]
                anisotropy = 1 - finsler_weight * np.cos(4*(angles[y, x]-theta0))
                dirac = (1 + np.cos(np.pi*v/epsilon))/(2*epsilon)*(abs(v) <= epsilon)
                edge = dirac * (advection_gain*(gx[y,x]*nx[y,x]+gy[y,x]*ny[y,x])
                                + g[y,x]*anisotropy*curvature)
                balloon = alpha_spf*g[y,x]*dirac*spf[y,x]
                value = v + dt*(mu*(lap-curvature)+lambda_len*edge+balloon)
                if not np.isfinite(value):
                    raise ValueError('ACM diverged numerically')
                updated[y, x] = value
        phi, updated = updated, phi
    return phi
