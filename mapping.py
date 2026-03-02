"""
mapping.py — Spatial grid interpolation, scan-direction masking, and map alignment
===================================================================================

Tools for mapping irregularly-sampled AFM scan positions onto regular
grids, aligning maps acquired at different frequencies, and in-painting
missing grid cells.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.fft import dctn, idctn


# ═══════════════════════════════════════════════════════════════
#  Low-level grid helpers  (original API preserved)
# ═══════════════════════════════════════════════════════════════

def nearest_on_grid(Y, X, Ym_grid, Xm_grid):
    P = np.column_stack((Y, X))
    tree = cKDTree(P)
    Q = np.column_stack((Ym_grid.ravel(), Xm_grid.ravel()))
    _, idx = tree.query(Q)
    return idx.reshape(Ym_grid.shape)


def regular_mesh(Y, X, ny=100, nx=100, crop=0.05):
    dx = X.max() - X.min()
    dy = Y.max() - Y.min()
    xm_ = np.linspace(X.min() + dx * crop, X.max() - dx * crop, nx)
    ym_ = np.linspace(Y.min() + dy * crop, Y.max() - dy * crop, ny)
    ym, xm = np.meshgrid(ym_, xm_)
    idx = nearest_on_grid(Y, X, ym, xm)
    return idx, ym, xm


def scalar_map(values, X, Y, ny=100, nx=100, crop=0.05):
    idx, ym, xm = regular_mesh(Y, X, ny, nx, crop)
    img = values[idx]
    return img, ym, xm


# ═══════════════════════════════════════════════════════════════
#  Scan-direction masking
# ═══════════════════════════════════════════════════════════════

def compute_scan_masks(x_pos: np.ndarray):
    """
    Use gradient of X sensor to distinguish scan directions.

    In a raster scan the X position oscillates:
      Row going "right" → X increasing → gradient > 0
      Row going "left"  → X decreasing → gradient < 0

    Returns
    -------
    lr_mask : bool array — left-to-right scans  (X decreasing / gradient < 0).
    rl_mask : bool array — right-to-left scans  (X increasing / gradient > 0).

    NOTE: "left-to-right" / "right-to-left" refer to the physical
    scan direction, which is *inverted* relative to the sensor
    voltage gradient on this instrument (sensor polarity is flipped).
    """
    xd = np.gradient(x_pos.ravel())
    lr_mask = xd < 0      # physical left→right  (sensor decreasing)
    rl_mask = xd > 0      # physical right→left  (sensor increasing)
    return lr_mask, rl_mask


# ═══════════════════════════════════════════════════════════════
#  Build sampling grid  (with scan-direction filtering)
# ═══════════════════════════════════════════════════════════════

def build_sampling_grid(x_pos, y_pos, grid_size, scan_dir="Both"):
    """
    Build a regular grid and map each cell to the nearest curve.

    Parameters
    ----------
    x_pos, y_pos : 1-D arrays — per-curve positions [µm].
    grid_size : int — grid resolution along X.
    scan_dir : {"Both", "Left→Right", "Right→Left"}

    Returns
    -------
    cx, cy : 1-D arrays — grid cell centres [µm].
    idx_grid : (ny, nx) int array — global curve index per cell.
    nx, ny : grid dimensions.
    active_mask : bool array — which curves are included.
    """
    lr_mask, rl_mask = compute_scan_masks(x_pos)

    if scan_dir == "Left→Right":
        active = lr_mask
    elif scan_dir == "Right→Left":
        active = rl_mask
    else:
        active = np.ones(len(x_pos), dtype=bool)

    if not active.any():
        active = np.ones(len(x_pos), dtype=bool)

    global_idx = np.where(active)[0]
    xr = x_pos[active]
    yr = y_pos[active]

    xmin, xmax = xr.min(), xr.max()
    ymin, ymax = yr.min(), yr.max()
    dx = max(xmax - xmin, 1e-12)
    dy = max(ymax - ymin, 1e-12)

    nx = grid_size
    ny = max(int(round(grid_size * dy / dx)), 1)

    cx = np.linspace(xmin + dx / (2 * nx), xmax - dx / (2 * nx), nx)
    cy = np.linspace(ymin + dy / (2 * ny), ymax - dy / (2 * ny), ny)
    GX, GY = np.meshgrid(cx, cy)

    tree = cKDTree(np.column_stack((xr, yr)))
    _, local_idx = tree.query(np.column_stack((GX.ravel(), GY.ravel())))
    idx_grid = global_idx[local_idx].reshape(ny, nx)

    return cx, cy, idx_grid, nx, ny, active


# ═══════════════════════════════════════════════════════════════
#  Grid in-painting  (interpolation of missing cells)
# ═══════════════════════════════════════════════════════════════

def interp_nearest(values, mask, nrows, ncols):
    """KDTree nearest-neighbour fill of invalid pixels."""
    filled = values.copy()
    if mask.all():
        return filled
    ky, kx = np.where(mask)
    my, mx = np.where(~mask)
    if len(ky) == 0 or len(my) == 0:
        return filled
    tree = cKDTree(np.column_stack((ky, kx)))
    _, idx = tree.query(np.column_stack((my, mx)))
    filled[my, mx] = values[ky[idx], kx[idx]]
    return filled


def interp_tv(values, mask, nrows, ncols,
              weight=0.05, n_iter=500, dt=0.15):
    """Total-Variation in-painting (anisotropic, iterative)."""
    u = values.copy().astype(np.float64)
    known_mean = np.nanmean(u[mask]) if mask.any() else 0.0
    u[~mask] = known_mean

    for _ in range(n_iter):
        gx = np.zeros_like(u)
        gy = np.zeros_like(u)
        gx[:, :-1] = np.diff(u, axis=1)
        gy[:-1, :] = np.diff(u, axis=0)
        mag = np.sqrt(gx ** 2 + gy ** 2 + 1e-8)
        nx_ = gx / mag
        ny_ = gy / mag

        div = np.zeros_like(u)
        div[:, 1:]  += np.diff(nx_, axis=1)
        div[:, 0]   += nx_[:, 0]
        div[1:, :]  += np.diff(ny_, axis=0)
        div[0, :]   += ny_[0, :]

        u[~mask] += dt * weight * div[~mask]

    return u


def interp_cosine(values, mask, nrows, ncols, cutoff_frac=0.3):
    """DCT low-pass interpolation."""
    filled = interp_nearest(values, mask, nrows, ncols)
    C = dctn(filled, type=2, norm="ortho")
    row_freq = np.arange(nrows)
    col_freq = np.arange(ncols)
    CF, RF   = np.meshgrid(col_freq, row_freq)
    r = np.sqrt((RF / max(nrows, 1)) ** 2 + (CF / max(ncols, 1)) ** 2)
    lp = r <= cutoff_frac
    C[~lp] = 0.0
    smooth = idctn(C, type=2, norm="ortho")
    smooth[mask] = values[mask]
    return smooth


def apply_interp(arr, mask, method, nrows, ncols):
    """Dispatch to the chosen interpolation method."""
    arr_clean = np.where(mask, arr, 0.0)
    if method.startswith("Nearest"):
        return interp_nearest(arr_clean, mask, nrows, ncols)
    elif method.startswith("Total"):
        return interp_tv(arr_clean, mask, nrows, ncols)
    elif method.startswith("Cosine"):
        return interp_cosine(arr_clean, mask, nrows, ncols)
    return arr_clean
