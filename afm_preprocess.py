"""
afm_preprocess.py — Contact-point detection, F-δ extraction, mapping worker
============================================================================
"""

import numpy as np

from afm_optimize_cp import _fdelta_from_cp, _sneddon_nointercept


# ═══════════════════════════════════════════════════════════════
#  Contact-point detection
# ═══════════════════════════════════════════════════════════════

def get_dist(za, da, maxth=0.9):
    """
    Point-to-line distance for contact-point detection.
    """
    x01 = [0, za[np.argmax(da)]]
    y01 = [0, da.max()]
    dx  = np.diff(x01)
    dy  = np.diff(y01)
    denom = np.sqrt(dx * dx + dy * dy)

    vx = za - x01[0]
    vy = da - y01[0]
    dist = np.abs((dx * vy - dy * vx) / denom)

    return dist, [y01, x01]


def fast_CPind(z, d):
    """
    Fast contact-point index via background subtraction + distance method.
    """
    zm = np.argmax(z)
    dl, zl = d[:zm], z[:zm]

    W  = len(dl) // 2
    pl = np.polyfit(zl[W // 2 : W], dl[W // 2 : W], 1)

    bkg      = np.polyval(pl, zl)
    dl_sub   = dl - bkg

    skip = 40
    dist, _ = get_dist(zl[skip:], dl_sub[skip:])
    cp = np.argmax(dist) + skip

    return cp, dist


def improved_CPind(z, d, skip_frac=0.20):
    """
    Improved contact-point detector with tuneable baseline skip.
    """
    zm = np.argmax(z)
    zl, dl = z[:zm], d[:zm]
    N    = len(dl)
    skip = max(int(N * skip_frac), 2)

    bg_end = min(skip + max((N - skip) // 2, 20), N - 1)
    p_bg   = np.polyfit(zl[skip:bg_end], dl[skip:bg_end], 1)
    dl_sub = dl - np.polyval(p_bg, zl)

    zc, dc = zl[skip:], dl_sub[skip:]
    peak   = np.argmax(dc)
    x1     = zc[peak] - zc[0]
    y1     = dc[peak]
    denom  = np.sqrt(x1 ** 2 + y1 ** 2)

    if denom == 0:
        return skip, dc

    dist = np.abs(x1 * dc - y1 * (zc - zc[0])) / denom
    return np.argmax(dist) + skip, dist


def get_Fdelta(z, d, cp, inv=140, k=0.09):
    """
    Compute indentation δ and force F from raw (z, d) at contact point *cp*.
    """
    try:
        invols = inv * 1e-9
        DC     = d - np.median(d[max(cp - 2, 0) : max(cp - 1, 1)])
        F      = DC * k * invols
        zm     = np.argmax(z)
        FCi    = F[cp:zm]
        ZCi    = z[cp:zm]
        fmax   = np.argmax(FCi)
        FCi, ZCi = FCi[:fmax], ZCi[:fmax]
        DELTA  = ZCi - FCi / k - ZCi[0]
        return np.stack([DELTA, FCi])
    except Exception:
        return np.array([[0], [0]])


# ═══════════════════════════════════════════════════════════════
#  Downsample index correction
# ═══════════════════════════════════════════════════════════════

def correct_indices_for_ds(cp_auto, cp_offset_full, n_fit_full, ds):
    """
    When the FC is downsampled by *ds*, scale CP offset and N-fit.
    """
    if ds <= 1:
        return cp_offset_full, n_fit_full
    cp_off_ds = max(int(round(cp_offset_full / ds)), -200)
    n_fit_ds  = max(int(round(n_fit_full / ds)), 10)
    return cp_off_ds, n_fit_ds


# ═══════════════════════════════════════════════════════════════
#  Mapping worker  (used by ProcessPoolExecutor)
# ═══════════════════════════════════════════════════════════════

def process_single_curve(args):
    """
    Process one force curve for the mapping grid.

    Designed for ProcessPoolExecutor — all data passed in *args* tuple.

    Topography [µm] = tip_offset [V] × tip_cal [µm/V]
                    + zs[cp]     [V] × stage_cal [µm/V]

    The tip piezo z[cp] is the fast oscillation used for probing;
    it does NOT contribute to surface topography.

    Parameters (packed in *args*)
    ----------
    ci : int — global curve index
    z_i, d_i : arrays — Z tip and deflection channels
    zs_i : array — Z sensor (stage) channel
    cp_off_ds : int — CP offset (downsampled index space)
    n_fit_ds : int — fit-point count (downsampled space)
    inv, k, nu, alpha : float — cantilever / model params
    tip_offset_val : float or None — tip Z offset voltage [V]
    tip_cal : float — tip offset calibration [µm/V]  (default 0.65)
    stage_cal : float — stage sensor calibration [µm/V]  (default 30.0)

    Returns
    -------
    (ci, E_Pa, topo_um, R2)
    """
    (ci, z_i, d_i, zs_i, cp_off_ds, n_fit_ds,
     inv, k, nu, alpha,
     tip_offset_val, tip_cal, stage_cal) = args

    zm_i = np.argmax(z_i)

    try:
        cp_a, _ = improved_CPind(z_i, d_i, skip_frac=0.20)
    except Exception:
        cp_a = len(z_i) // 4

    cp_i = int(np.clip(cp_a + cp_off_ds, 0, zm_i - 10))

    # ── Topography [µm] ──
    # tip_offset [V] × tip_cal [µm/V]  +  zs[cp] [V] × stage_cal [µm/V]
    topo_um = float(zs_i[cp_i]) * stage_cal
    if tip_offset_val is not None:
        topo_um += tip_offset_val * tip_cal

    # ── Sneddon fit ──
    delta_i, F_i = _fdelta_from_cp(z_i, d_i, cp_i, inv=inv, k=k)
    n_use = min(n_fit_ds, len(delta_i))
    if n_use >= 10:
        E_i, R2_i, _ = _sneddon_nointercept(
            delta_i[:n_use], F_i[:n_use], nu=nu, alpha=alpha,
        )
        E_val  = E_i if np.isfinite(E_i) else np.nan
        R2_val = R2_i if np.isfinite(R2_i) else np.nan
    else:
        E_val  = np.nan
        R2_val = np.nan

    return (ci, E_val, topo_um, R2_val)
