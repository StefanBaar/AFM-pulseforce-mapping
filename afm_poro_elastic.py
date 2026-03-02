import numpy as np

from scipy.optimize import curve_fit

def poroelastic_scaling(f, E_inf, E_0, f_c, n=0.5):
    """
    Poroelastic scaling law for apparent modulus vs frequency

    Parameters
    ----------
    f : array
        Frequency [Hz]
    E_inf : float
        Drained modulus
    E_0 : float
        Undrained modulus
    f_c : float
        Crossover frequency
    n : float
        Scaling exponent (0.5 for cone)
    """
    return E_inf + (E_0 - E_inf) / (1 + (f_c / f)**n)


def fit_poroelastic_scaling(
    freq,
    E_app,
    n=0.5,
    bounds=None,
):
    """
    Fit poroelastic scaling law to apparent modulus vs frequency.

    Parameters
    ----------
    freq : array_like
        Frequencies [Hz]
    E_app : array_like
        Apparent moduli from Sneddon fits [Pa]
    n : float
        Scaling exponent (0.5 for conical indenter)
    bounds : tuple or None
        Optional bounds for (E_inf, E_0, f_c)

    Returns
    -------
    result : dict
        Fit parameters and uncertainties
    """

    freq = np.asarray(freq, dtype=float)
    E_app = np.asarray(E_app, dtype=float)

    # --- Robust initial guesses ---
    E_inf0 = np.percentile(E_app, 10)
    E_00   = np.percentile(E_app, 90)
    f_c0   = np.median(freq)

    p0 = (E_inf0, E_00, f_c0)

    if bounds is None:
        bounds = (
            (0.0, 0.0, np.min(freq) * 1e-3),
            (np.inf, np.inf, np.max(freq) * 1e3),
        )

    # Model with fixed n (closure → fast)
    def model(f, E_inf, E_0, f_c):
        return poroelastic_scaling(f, E_inf, E_0, f_c, n)

    popt, pcov = curve_fit(
        model,
        freq,
        E_app,
        p0=p0,
        bounds=bounds,
        maxfev=10000,
    )

    perr = np.sqrt(np.diag(pcov))

    return popt, pcov, perr
