"""
afm_calibration.py — Hysteresis correction via master curve
===========================================================
"""

import numpy as np
from pathlib import Path


def read_hysteresis_curve(freq="300Hz") -> np.ndarray:
    """Load the master hysteresis curve for a given frequency."""
    base = Path("補正用データ").resolve()
    full_path = base / freq / "mean_FCdata.txt"
    return np.loadtxt(str(full_path))


def correct_hyst(ztip: np.ndarray, hyst_curve_raw: np.ndarray) -> np.ndarray:
    """
    Hysteresis correction using a master curve.

    Splits approach / retract, finds the nearest Z position on
    each branch of the master curve, and returns corrected Z [m].

    Parameters
    ----------
    ztip : 1-D array — Z-tip input voltage [V].
    hyst_curve_raw : 2-D array (N, 2) — master curve [Z_pos, Z_voltage].

    Returns
    -------
    corrected : 1-D array — corrected Z position [m].
    """
    sample     = int(hyst_curve_raw.shape[0] / ztip.shape[0])
    hyst_curve = (hyst_curve_raw[::sample]
                  * ztip.max() / hyst_curve_raw[:, 1].max())

    # --- Split approach / retract ---
    fc_peak  = np.argmax(ztip)
    app_data = ztip[: fc_peak + 1]
    ret_data = ztip[fc_peak:]

    hyst_peak  = np.argmax(hyst_curve[:, 1])
    app_hyst   = hyst_curve[: hyst_peak + 1]
    ret_hyst   = hyst_curve[hyst_peak:]

    # --- Nearest-neighbour lookup per branch ---
    def nn_lookup(data, ref):
        idx = np.abs(ref[:, 1] - data[:, np.newaxis]).argmin(axis=1)
        return ref[:, 0][idx]

    corrected = np.empty_like(ztip)
    corrected[: fc_peak + 1] = nn_lookup(app_data, app_hyst)
    corrected[fc_peak:]      = nn_lookup(ret_data, ret_hyst)

    return corrected * 1e-9          # nm → m
