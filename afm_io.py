"""
afm_io.py — AFM data I/O with cross-platform path handling
===========================================================
Reads TDMS force-curve files and associated metadata (config.txt).
All paths use pathlib.Path for Mac / Windows / Linux compatibility.
"""

import re
import numpy as np
from pathlib import Path
from nptdms import TdmsFile


# ───────────────────────────────────────────────────────────────
#  Cantilever defaults  (Olympus BioLever-mini series)
# ───────────────────────────────────────────────────────────────

CANTILEVER_DEFAULTS = {
    #              InvOLS [nm],  k [N/m],  ν,    α [°]
    "AC40":       (140.0,        0.09,     0.5,  17.5),
    "AC160":      (140.0,       26.0,      0.5,  17.5),
    "AC240":      (140.0,        2.0,      0.5,  17.5),
}

_DEFAULT_CANTILEVER = "AC40"


def get_cantilever_defaults(name: str) -> dict:
    """
    Return default cantilever parameters for a known probe type.

    Matching is prefix-based: "AC40TS-R3" → "AC40".
    Falls back to AC40 defaults if unrecognised.
    """
    upper = name.upper().strip()
    for prefix, (inv, k, nu, alpha) in CANTILEVER_DEFAULTS.items():
        if upper.startswith(prefix):
            return dict(invols=inv, k=k, nu=nu, alpha=alpha)
    inv, k, nu, alpha = CANTILEVER_DEFAULTS[_DEFAULT_CANTILEVER]
    return dict(invols=inv, k=k, nu=nu, alpha=alpha)


# ───────────────────────────────────────────────────────────────
#  Settings container
# ───────────────────────────────────────────────────────────────

class AFMSettings:
    """Simple container for AFM experiment metadata."""

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def __repr__(self):
        items = ", ".join(f"{k}={v}" for k, v in self.__dict__.items())
        return f"AFMSettings({items})"


# ───────────────────────────────────────────────────────────────
#  Metadata parser
# ───────────────────────────────────────────────────────────────

def load_afm_settings(path) -> AFMSettings:
    """
    Parse the ``config.txt`` next to a TDMS file.

    Tries Shift-JIS / CP932 / UTF-8 encodings (Japanese metadata).
    """
    config_path = Path(path) / "config.txt"

    encodings = ["shift_jis", "cp932", "utf-8", "utf-8-sig"]
    text = None
    for enc in encodings:
        try:
            text = config_path.read_text(encoding=enc, errors="strict")
            break
        except Exception:
            continue

    if text is None:
        raise UnicodeError(
            f"Could not decode metadata file: {config_path}"
        )

    def extract(pattern, name, cast=float):
        m = re.search(pattern, text)
        if not m:
            raise ValueError(f"{name} not found in {config_path}")
        return cast(m.group(1))

    freq        = extract(r"周波数\(Hz\):\s*([0-9.]+)",           "frequency")
    XStep       = extract(r"XStep:\s*([0-9.]+)",                  "XStep")
    YStep       = extract(r"YStep:\s*([0-9.]+)",                  "YStep")
    XSize       = extract(r"X計測範囲\(μm\):\s*([0-9.]+)",        "XSize")
    YSize       = extract(r"Y計測範囲\(μm\):\s*([0-9.]+)",        "YSize")
    FC_samples  = extract(r"FCあたりのデータ取得点数:\s*([0-9]+)", "FC_samples", int)
    phase_start = extract(r"データ取得開始位相:\s*([0-9.]+)",      "phase_start")
    phase_end   = extract(r"データ取得終了位相:\s*([0-9.]+)",      "phase_end")

    try:
        cantilever = extract(r"カンチレバー種類:\s*(\S+)", "cantilever", str)
    except ValueError:
        cantilever = "unknown"

    return AFMSettings(
        frequency=freq, XStep=XStep, YStep=YStep,
        XSize=XSize, YSize=YSize, FC_samples=FC_samples,
        phase_start=phase_start, phase_end=phase_end,
        cantilever=cantilever,
    )


# ───────────────────────────────────────────────────────────────
#  Single force-curve reader
# ───────────────────────────────────────────────────────────────

def get_single_FC(path, index=0):
    """Return (z, d, zs) arrays for one force curve at *index*."""
    folder   = Path(path)
    tdms     = TdmsFile.open(str(folder / "ForceCurve.tdms"))
    settings = load_afm_settings(folder)
    chunk    = int(settings.FC_samples)

    d_ch  = tdms["Forcecurve"].channels()[0]
    z_ch  = tdms["Forcecurve"].channels()[1]
    zs_ch = tdms["Forcecurve"].channels()[2]

    s, e = index * chunk, (index + 1) * chunk
    return (np.array(z_ch[s:e]),
            np.array(d_ch[s:e]),
            np.array(zs_ch[s:e]))


# ───────────────────────────────────────────────────────────────
#  Sensor-file loaders
# ───────────────────────────────────────────────────────────────

def load_sensor_file(path, filename):
    """Load a whitespace-delimited sensor file; return None on failure."""
    fpath = Path(path) / filename
    if not fpath.exists():
        return None
    try:
        return np.loadtxt(str(fpath)).ravel()
    except Exception:
        return None


def load_tip_offset(path, n_curves):
    """
    Load per-curve tip Z offset from ``Z tip offset.txt``.

    Returns np.ndarray of shape (n_curves,), or None if not found.
    """
    raw = load_sensor_file(path, "Z tip offset.txt")
    if raw is not None and len(raw) >= n_curves:
        return raw[:n_curves]
    return None


def _rescale_to_range(arr, phys_size):
    """Linearly map an array from its own [min, max] to [0, phys_size]."""
    lo, hi = arr.min(), arr.max()
    span = hi - lo
    if span < 1e-15:
        return np.zeros_like(arr)
    return (arr - lo) / span * phys_size


def load_positions(path, nc, xs, ys, xsz, ysz, no_y):
    """
    Load X / Y / Z sensor positions for *nc* force curves.

    Positions are always returned in **µm**, using XSize / YSize
    from config.txt to calibrate sensor voltages.

    Parameters
    ----------
    path : str or Path — measurement directory.
    nc : int — number of curves.
    xs, ys : float — XStep, YStep (number of scan points per axis).
    xsz, ysz : float — XSize, YSize (scan range in µm).
    no_y : bool — ignore Y sensor, synthesise from config.

    Returns
    -------
    (x_pos_um, y_pos_um, z_stage, tip_offset, info_str)
    """
    x_raw = load_sensor_file(path, "Xsensors.txt")
    y_raw = load_sensor_file(path, "Ysensors.txt")
    z_raw = load_sensor_file(path, "Zsensors.txt")
    tip_raw = load_tip_offset(path, nc)

    has_x = x_raw is not None and len(x_raw) >= nc
    has_y = y_raw is not None and len(y_raw) >= nc and not no_y

    nx_s = max(int(xs), 1)
    ny_s = max(int(ys), 1)

    if no_y:
        # Y sensor broken → synthesise BOTH from config in µm
        xp = np.array([(i % nx_s) * xsz / max(nx_s - 1, 1)
                        for i in range(nc)])
        yp = np.array([(i // nx_s) * ysz / max(ny_s - 1, 1)
                        for i in range(nc)])
    elif has_x and has_y:
        # Both sensors available → rescale to physical µm
        xp = _rescale_to_range(x_raw[:nc], xsz)
        yp = _rescale_to_range(y_raw[:nc], ysz)
    elif has_x:
        # Only X sensor → rescale X, synthesise Y
        xp = _rescale_to_range(x_raw[:nc], xsz)
        yp = np.array([(i // nx_s) * ysz / max(ny_s - 1, 1)
                        for i in range(nc)])
    else:
        # No sensors → fully synthetic
        xp = np.array([(i % nx_s) * xsz / max(nx_s - 1, 1)
                        for i in range(nc)])
        yp = np.array([(i // nx_s) * ysz / max(ny_s - 1, 1)
                        for i in range(nc)])

    z_stage = z_raw[:nc] if z_raw is not None and len(z_raw) >= nc else None

    parts = []
    parts.append(f"X: {'✓ sensor' if has_x else '✗ synth'}")
    parts.append(f"Y: {'✓ sensor' if has_y else '✗ synth'}"
                 + (" (OFF)" if no_y else ""))
    parts.append(f"Z: {'✓' if z_raw is not None else '✗'}")
    parts.append(f"TipOff: {'✓' if tip_raw is not None else '✗'}")
    info = "  ·  ".join(parts)

    return xp, yp, z_stage, tip_raw, info


# ───────────────────────────────────────────────────────────────
#  Dataset browsing helpers
# ───────────────────────────────────────────────────────────────

def parse_date_time(dirpath):
    """
    Extract (date_label, time_label) from a measurement directory path.
    Uses the last two path components.
    """
    parts = Path(dirpath).parts
    if len(parts) >= 2:
        return parts[-2], parts[-1]
    elif len(parts) == 1:
        return parts[-1], ""
    return str(dirpath), ""


# ───────────────────────────────────────────────────────────────
#  Frequency sorter
# ───────────────────────────────────────────────────────────────

def sort_frequencies(path_list):
    """
    Parse frequency strings (e.g. '300Hz', '1kHz') from paths.
    Returns [hz_values_sorted, paths_sorted, folder_names_sorted].
    """
    hz_values = []
    for p in path_list:
        match = re.search(r"(\d+)(k?Hz)", str(p))
        if match:
            val = int(match.group(1))
            if match.group(2) == "kHz":
                val *= 1000
            hz_values.append(val)
        else:
            hz_values.append(0)

    order = sorted(range(len(hz_values)), key=lambda i: hz_values[i])
    order = np.asarray(order)

    paths_arr = np.asarray(path_list)
    hz_arr    = np.asarray(hz_values)
    names = [Path(p).parent.name for p in paths_arr[order]]

    return [hz_arr[order], paths_arr[order], names]
