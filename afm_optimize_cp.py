"""
afm_optimize_cp.py  (v6)
========================
Three-step contact-point and E₀ optimisation.

Step 1 — Coarse CP via intercept minimisation (large step):
    √F = m·δ + c → true CP ≈ argmin |c|  (R² > threshold).

Step 2 — Fine CP via max R² at small N (step = 1):
    At N_test points (default 15), the Sneddon zero-intercept fit
    gives best R² precisely at the true CP, because:
      • CP too early → first points are noise → R² drops
      • CP too late  → δ doesn't start at 0  → model mismatch

Step 3 — N-point sweep at refined CP:
    Fit first N = 10, 11, ... N_total points.  Small N → E ≈ E₀
    (instantaneous modulus) because the material hasn't relaxed yet.
    Peak R² gives the optimal fitting range.

Also: Ting SLS with trapezoidal convolution, (E∞, τ) landscape.
"""

import numpy as np


# ═══════════════════════════════════════════════════════════════════
#  F-δ from raw (z, d) at candidate CP
# ═══════════════════════════════════════════════════════════════════

def _fdelta_from_cp(z, d, cp, inv=140.0, k=0.09):
    """F [N] and δ [m] from candidate CP.  Approach branch, truncated at F_max."""
    invols = inv * 1e-9
    bl_lo = max(cp - 2, 0)
    bl_hi = max(cp - 1, bl_lo + 1)
    d_bl  = d - np.median(d[bl_lo:bl_hi])
    F_all = d_bl * k * invols
    zm = np.argmax(z)
    F_app, Z_app = F_all[cp:zm], z[cp:zm]
    if len(F_app) < 10:
        return np.array([]), np.array([])
    fmax = np.argmax(F_app)
    if fmax < 8:
        return np.array([]), np.array([])
    F_app, Z_app = F_app[:fmax], Z_app[:fmax]
    delta = Z_app - F_app / k - Z_app[0]
    return delta, F_app


# ═══════════════════════════════════════════════════════════════════
#  Sneddon fits
# ═══════════════════════════════════════════════════════════════════

def _sneddon_with_intercept(delta, F, nu=0.5, alpha=17.5):
    """√|F| = m·δ + c.  Returns (E, c, R², N)."""
    N = len(delta)
    if N < 6 or np.ptp(delta) == 0:
        return np.nan, np.nan, np.nan, 0
    A = (np.pi * (1 - nu**2)) / (2 * np.tan(np.radians(alpha)))
    y = np.sqrt(np.abs(F))
    try:
        p = np.polyfit(delta, y, 1)
    except Exception:
        return np.nan, np.nan, np.nan, 0
    m, c = p[0], p[1]
    if m <= 0:
        return np.nan, np.nan, np.nan, 0
    E = A * m**2
    yp = np.polyval(p, delta)
    ss_res = np.sum((y - yp)**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    R2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return E, c, R2, N


def _sneddon_nointercept(delta, F, nu=0.5, alpha=17.5):
    """√F = m·δ  (through origin).  Returns (E, R², N)."""
    N = len(delta)
    if N < 6 or np.ptp(delta) == 0:
        return np.nan, np.nan, 0
    A = (np.pi * (1 - nu**2)) / (2 * np.tan(np.radians(alpha)))
    y = np.sqrt(np.abs(F))
    denom = np.sum(delta**2)
    if denom == 0:
        return np.nan, np.nan, 0
    m = np.sum(delta * y) / denom
    if m <= 0:
        return np.nan, np.nan, 0
    E = A * m**2
    yp = m * delta
    ss_res = np.sum((y - yp)**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    R2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return E, R2, N


# ═══════════════════════════════════════════════════════════════════
#  Three-step optimisation
# ═══════════════════════════════════════════════════════════════════

def optimize_cp_delta(
    z, d, cp_center,
    cp_half_window=300, cp_step=3,
    fine_window=20,
    N_test=15, N_min=10,
    inv=140.0, k=0.09, nu=0.5, alpha=17.5,
    R2_threshold=0.90,
    R2_N_threshold=0.90,
):
    """
    Three-step optimisation of contact point and fitting range.

    Parameters
    ----------
    cp_center        : initial CP estimate (e.g. from fast_CPind)
    cp_half_window   : ± range for coarse sweep [index]
    cp_step          : step for coarse sweep
    fine_window      : ± range for fine sweep (step = 1) [index]
    N_test           : number of points for fine CP refinement
    N_min            : minimum points for N-sweep (step 3)
    R2_threshold     : min R² for valid CP in step 1
    R2_N_threshold   : R² threshold for step 3: pick FIRST N where
                       R² ≥ this value → E ≈ E₀ (before relaxation)

    Returns
    -------
    dict with all diagnostics and results
    """
    zm = np.argmax(z)

    # ═══════════════════════════════
    # STEP 1: Coarse CP (intercept)
    # ═══════════════════════════════
    cp_lo = max(cp_center - cp_half_window, 5)
    cp_hi = min(cp_center + cp_half_window, zm - 10)
    cp_coarse = np.arange(cp_lo, cp_hi, cp_step)
    n_coarse = len(cp_coarse)

    coarse_E = np.full(n_coarse, np.nan)
    coarse_c = np.full(n_coarse, np.nan)
    coarse_R2 = np.full(n_coarse, np.nan)
    coarse_N = np.zeros(n_coarse, dtype=int)

    for i, cp in enumerate(cp_coarse):
        d_full, F_full = _fdelta_from_cp(z, d, int(cp), inv, k)
        if len(d_full) < 10:
            continue
        E, c, R2, N = _sneddon_with_intercept(d_full, F_full, nu, alpha)
        coarse_E[i] = E; coarse_c[i] = c
        coarse_R2[i] = R2; coarse_N[i] = N

    valid = (np.isfinite(coarse_R2) & (coarse_R2 > R2_threshold)
             & (coarse_N > 10))
    if not valid.any():
        valid = (np.isfinite(coarse_R2) & (coarse_R2 > 0.5)
                 & (coarse_N > 10))
    if not valid.any():
        raise RuntimeError("No valid CP candidates — check data.")

    abs_c = np.where(valid, np.abs(coarse_c), np.inf)
    cp_rough = int(cp_coarse[np.argmin(abs_c)])

    # ═══════════════════════════════
    # STEP 2: Fine CP (max R² at N_test)
    # ═══════════════════════════════
    fine_lo = max(cp_rough - fine_window, 5)
    fine_hi = min(cp_rough + fine_window, zm - 10)
    cp_fine = np.arange(fine_lo, fine_hi + 1)    # step = 1
    n_fine = len(cp_fine)

    fine_E  = np.full(n_fine, np.nan)
    fine_R2 = np.full(n_fine, np.nan)

    for i, cp in enumerate(cp_fine):
        d_try, F_try = _fdelta_from_cp(z, d, int(cp), inv, k)
        if len(d_try) < N_test:
            continue
        E, R2, _ = _sneddon_nointercept(d_try[:N_test], F_try[:N_test],
                                         nu, alpha)
        fine_E[i] = E
        fine_R2[i] = R2

    # Best: max R² at N_test
    valid_fine = np.isfinite(fine_R2) & (fine_R2 > 0)
    if valid_fine.any():
        best_fine = np.nanargmax(np.where(valid_fine, fine_R2, -np.inf))
        cp_best = int(cp_fine[best_fine])
    else:
        cp_best = cp_rough  # fallback

    # ═══════════════════════════════
    # STEP 3: N-point sweep at best CP
    # ═══════════════════════════════
    delta_all, F_all = _fdelta_from_cp(z, d, cp_best, inv, k)
    N_total_pts = len(delta_all)

    N_range = np.arange(max(N_min, 10), N_total_pts + 1)
    E_sweep  = np.full(len(N_range), np.nan)
    R2_sweep = np.full(len(N_range), np.nan)

    for i, n in enumerate(N_range):
        E_sweep[i], R2_sweep[i], _ = \
            _sneddon_nointercept(delta_all[:n], F_all[:n], nu, alpha)

    # Pick the FIRST N where R² exceeds the threshold.
    # This gives the smallest window with a reliable fit → E ≈ E₀,
    # before viscoelastic relaxation pulls E down.
    crossed = np.where(np.isfinite(R2_sweep)
                       & (R2_sweep >= R2_N_threshold))[0]
    if len(crossed) > 0:
        best_n_idx = crossed[0]
    else:
        # Fallback: best R² overall
        valid_sw = np.isfinite(R2_sweep)
        best_n_idx = (np.nanargmax(R2_sweep) if valid_sw.any()
                      else len(N_range) - 1)

    N_best  = int(N_range[best_n_idx])
    E_best  = E_sweep[best_n_idx]
    R2_best = R2_sweep[best_n_idx]

    # Recompute best-fit curve
    delta_fit = delta_all[:N_best]
    F_fit     = F_all[:N_best]
    A = (np.pi * (1 - nu**2)) / (2 * np.tan(np.radians(alpha)))
    y = np.sqrt(np.abs(F_fit))
    m = np.sum(delta_fit * y) / np.sum(delta_fit**2)
    geom = 1.0 / A
    F_model = geom * (A * m**2) * delta_fit**2

    return dict(
        # Step 1
        cp_coarse=cp_coarse, coarse_c=coarse_c, coarse_R2=coarse_R2,
        coarse_E=coarse_E, coarse_N=coarse_N,
        cp_rough=cp_rough,
        # Step 2
        cp_fine=cp_fine, fine_E=fine_E, fine_R2=fine_R2,
        # Step 3
        N_sweep_range=N_range, N_sweep_E=E_sweep, N_sweep_R2=R2_sweep,
        # Results
        cp_best=cp_best, N_best=N_best,
        E_best=E_best, R2_best=R2_best,
        R2_N_threshold=R2_N_threshold,
        delta_best=delta_fit, F_best=F_fit, F_fit_best=F_model,
        delta_all=delta_all, F_all=F_all,
    )


# ═══════════════════════════════════════════════════════════════════
#  Diagnostic: show fits at specific N values
# ═══════════════════════════════════════════════════════════════════

def plot_fits_at_N(delta, F, N_list=(10, 15, 20, 40),
                   nu=0.5, alpha=17.5, title=""):
    """2-row × len(N_list)-col: F-δ and √F-δ for each N."""
    import matplotlib.pyplot as plt
    A = (np.pi * (1 - nu**2)) / (2 * np.tan(np.radians(alpha)))
    geom = 1.0 / A
    ncols = len(N_list)
    fig, axes = plt.subplots(2, ncols, figsize=(4.5 * ncols, 7))
    if ncols == 1:
        axes = axes[:, None]

    for j, n in enumerate(N_list):
        nn = min(n, len(delta))
        dd, ff = delta[:nn], F[:nn]
        y = np.sqrt(np.abs(ff))
        denom = np.sum(dd**2)
        if denom > 0:
            m = np.sum(dd * y) / denom
            E = A * m**2
            Fm = geom * E * dd**2
            yp = m * dd
            ssr = np.sum((y - yp)**2)
            sst = np.sum((y - np.mean(y))**2)
            R2 = 1 - ssr / sst if sst > 0 else 0
        else:
            E, R2, Fm = 0, 0, np.zeros_like(dd)
            yp = np.zeros_like(y)

        ax = axes[0, j]
        ax.plot(dd * 1e9, ff * 1e9, "o", ms=4, color="C0", label="data")
        ax.plot(dd * 1e9, Fm * 1e9, "-r", lw=2, label="Sneddon")
        ax.set_xlabel("δ [nm]"); ax.set_ylabel("F [nN]")
        ax.set_title(f"N = {nn}\nE = {E/1e3:.1f} kPa,  R² = {R2:.5f}",
                      fontsize=10)
        ax.legend(fontsize=7)

        ax = axes[1, j]
        sqN = np.sqrt(1e9)
        ax.plot(dd * 1e9, y * sqN, "o", ms=4, color="C0")
        ax.plot(dd * 1e9, yp * sqN, "-r", lw=2)
        ax.set_xlabel("δ [nm]"); ax.set_ylabel("√F [√nN]")
        ax.set_title(f"Linearised N = {nn}", fontsize=10)

    fig.suptitle(title or "Sneddon fits at first N points",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════
#  Full diagnostic plot
# ═══════════════════════════════════════════════════════════════════

def plot_cp_Nsweep(result, freq_label=""):
    """Six-panel diagnostic."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f"CP + N-point optimisation  {freq_label}",
                 fontsize=13, y=0.98)

    # (a) Step 1: |intercept| vs CP
    ax = axes[0, 0]
    cp = result["cp_coarse"]
    v = np.isfinite(result["coarse_R2"]) & (result["coarse_R2"] > 0.5)
    ax.plot(cp[v], np.abs(result["coarse_c"][v]), "k-", lw=1)
    ax.axvline(result["cp_rough"], color="orange", ls="--", lw=2,
               label=f'rough = {result["cp_rough"]}')
    ax.axvline(result["cp_best"], color="r", ls="-", lw=2,
               label=f'final = {result["cp_best"]}')
    ax.set_xlabel("CP index"); ax.set_ylabel("|intercept|")
    ax.set_title("Step 1: coarse CP (intercept min)")
    ax.legend(fontsize=8)

    # (b) Step 2: fine R² at N_test
    ax = axes[0, 1]
    cpf = result["cp_fine"]
    vf = np.isfinite(result["fine_R2"])
    ax.plot(cpf[vf], result["fine_R2"][vf], ".-", color="C1", lw=1, ms=4)
    ax.axvline(result["cp_best"], color="r", ls="-", lw=2,
               label=f'best CP = {result["cp_best"]}')
    ax.set_xlabel("CP index"); ax.set_ylabel(f'R² (N={len(result["cp_fine"])})')
    ax.set_title(f'Step 2: fine CP (max R² at small N)')
    ax.legend(fontsize=8)

    # (c) Step 2: fine E at N_test
    ax = axes[0, 2]
    ax.plot(cpf[vf], result["fine_E"][vf] / 1e3, ".-", color="C2", lw=1, ms=4)
    ax.axvline(result["cp_best"], color="r", ls="-", lw=2)
    ax.set_xlabel("CP index"); ax.set_ylabel("E [kPa]")
    ax.set_title("E at small N vs CP — jumps at true CP")

    # (d) Step 3: E vs N
    ax = axes[1, 0]
    Nr = result["N_sweep_range"]
    ax.plot(Nr, result["N_sweep_E"] / 1e3, "k-", lw=1.5)
    ax.axvline(result["N_best"], color="r", ls="--", lw=2,
               label=f'N* = {result["N_best"]}')
    ax.set_xlabel("N points"); ax.set_ylabel("E [kPa]")
    ax.set_title("Step 3: E vs N (drops as relaxation grows)")
    ax.legend(fontsize=8)

    # (e) Step 3: R² vs N
    ax = axes[1, 1]
    ax.plot(Nr, result["N_sweep_R2"], "-", color="C1", lw=1.5)
    thr = result.get("R2_N_threshold", 0.90)
    ax.axhline(thr, color="green", ls=":", lw=2, alpha=0.7,
               label=f'threshold = {thr}')
    ax.axvline(result["N_best"], color="r", ls="--", lw=2,
               label=f'first N ≥ thr: N* = {result["N_best"]}\n'
                     f'R² = {result["R2_best"]:.5f}')
    ax.set_xlabel("N points"); ax.set_ylabel("R²")
    ax.set_title("R² vs N — first crossing = E₀ window")
    ax.legend(fontsize=8)

    # (f) Best fit F-δ
    ax = axes[1, 2]
    ax.plot(result["delta_all"] * 1e9, result["F_all"] * 1e9,
            ".", ms=1, color="lightgray", label="all data")
    ax.plot(result["delta_best"] * 1e9, result["F_best"] * 1e9,
            ".", ms=3, color="C0", label=f"first {result['N_best']} pts")
    ax.plot(result["delta_best"] * 1e9, result["F_fit_best"] * 1e9,
            "-r", lw=2, label="Sneddon fit")
    ax.set_xlabel("δ [nm]"); ax.set_ylabel("F [nN]")
    ax.set_title(f"E₀ = {result['E_best']/1e3:.1f} kPa, R² = {result['R2_best']:.4f}")
    ax.legend(fontsize=8)

    plt.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════
#  Ting SLS — trapezoidal convolution
# ═══════════════════════════════════════════════════════════════════

def ting_sls_force_scaled(delta_um, dt_us, E0_kPa, Einf_kPa, tau_us,
                          nu=0.5, alpha_deg=17.5):
    """
    Ting SLS force with trapezoidal convolution.
    δ [µm], dt [µs], E [kPa], τ [µs] → F [nN].

    F = K·E∞·δ² + K·(E₀−E∞)·H
    H[i] = a·H[i−1] + τ·(1−a)·½·(g[i−1]+g[i])
    g = d(δ²)/dt,  a = exp(−dt/τ)
    """
    delta = np.asarray(delta_um, dtype=np.float64)
    N = len(delta)
    K = (2 / np.pi) * np.tan(np.radians(alpha_deg)) / (1 - nu**2)

    g = np.gradient(delta**2, dt_us)
    H = np.zeros(N, dtype=np.float64)
    a = np.exp(-dt_us / tau_us)
    for i in range(1, N):
        H[i] = a * H[i-1] + tau_us * (1.0 - a) * 0.5 * (g[i-1] + g[i])

    return K * Einf_kPa * delta**2 + K * (E0_kPa - Einf_kPa) * H


def ting_residual_scaled(theta, delta_um, F_nN, dt_us,
                         nu=0.5, alpha_deg=17.5):
    """Residual for least_squares.  theta = (log E0, log Einf, log tau)."""
    logE0, logEinf, logtau = theta
    E0, Einf, tau = np.exp(logE0), np.exp(logEinf), np.exp(logtau)
    Fp = ting_sls_force_scaled(delta_um, dt_us, E0, Einf, tau,
                                nu, alpha_deg)
    r = Fp - F_nN
    if Einf > E0:
        r = r + (Einf - E0) * 10.0 * np.ones_like(r)
    return r


# ═══════════════════════════════════════════════════════════════════
#  (E∞, τ) landscape
# ═══════════════════════════════════════════════════════════════════

def einf_tau_landscape(delta_um, F_nN, dt_us, E0_kPa,
                       Einf_range_kPa, tau_range_us,
                       nu=0.5, alpha_deg=17.5):
    nE, nT = len(Einf_range_kPa), len(tau_range_us)
    MSE = np.full((nE, nT), np.nan)
    for i, Einf in enumerate(Einf_range_kPa):
        if Einf >= E0_kPa:
            continue
        for j, tau in enumerate(tau_range_us):
            Fp = ting_sls_force_scaled(delta_um, dt_us,
                                       E0_kPa, Einf, tau, nu, alpha_deg)
            MSE[i, j] = np.mean((Fp - F_nN)**2)
    return MSE


def plot_einf_tau_landscape(Einf_range, tau_range, MSE,
                            E0_kPa=None, best_Einf=None, best_tau=None,
                            log_tau=True):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, use_log in zip(axes, [False, True]):
        Z = np.log10(MSE + 1e-30) if use_log else MSE
        title = "log₁₀(MSE) [nN²]" if use_log else "MSE [nN²]"
        if log_tau:
            c = ax.pcolormesh(np.log10(tau_range), Einf_range, Z,
                              shading="auto", cmap="RdYlBu_r")
            ax.set_xlabel("log₁₀(τ [µs])")
        else:
            c = ax.pcolormesh(tau_range, Einf_range, Z,
                              shading="auto", cmap="RdYlBu_r")
            ax.set_xlabel("τ [µs]")
        ax.set_ylabel("E∞ [kPa]"); ax.set_title(title)
        plt.colorbar(c, ax=ax)
        if best_Einf is not None and best_tau is not None:
            tx = np.log10(best_tau) if log_tau else best_tau
            ax.plot(tx, best_Einf, "w*", ms=15, markeredgecolor="k", zorder=5)
        if E0_kPa is not None:
            ax.axhline(E0_kPa, ls="--", color="white", alpha=0.5,
                       label=f"E₀ = {E0_kPa:.1f} kPa")
            ax.legend(fontsize=9, loc="upper right")
    fig.suptitle("(E∞, τ) landscape at fixed E₀", fontsize=12)
    plt.tight_layout()
    return fig
