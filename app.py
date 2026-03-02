"""
AFM Force-Curve Analyser — Streamlit App (v10)
===============================================
Changes from v9
----------------
- Maps stacked vertically (topography on top, E below).
- Log-scale checkbox for E map.
- Aspect ratio matches physical XY dimensions.
- "Export plots" button saves all figures as publication-quality
  matplotlib PDFs/PNGs to a configurable path (default ./plots).
- Large fonts, proper axis labels, colorbars for journal figures.
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import shutil
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed

from nptdms import TdmsFile

from afm_io import (
    load_afm_settings, get_cantilever_defaults,
    load_positions, parse_date_time,
)
from afm_preprocess import (
    improved_CPind, correct_indices_for_ds, process_single_curve,
)
from afm_optimize_cp import _fdelta_from_cp, _sneddon_nointercept
from mapping import build_sampling_grid, apply_interp

# Suppress harmless warning from multiprocessing workers
logging.getLogger(
    "streamlit.runtime.scriptrunner_utils.script_run_context"
).setLevel(logging.ERROR)


# ═══════════════════════════════════════════════════════════════
#  Colours
# ═══════════════════════════════════════════════════════════════
C_APPROACH = "#0088FF"
C_RETRACT  = "#FF3366"
C_CP       = "#FF0000"
C_FIT      = "#FFD700"
C_FIT_PTS  = "#00CCFF"
C_ALL_PTS  = "#888888"
LW = 2.5


# ═══════════════════════════════════════════════════════════════
#  Page config
# ═══════════════════════════════════════════════════════════════
st.set_page_config(page_title="AFM Analyser", layout="wide")
st.title("AFM Force-Curve Analyser")


# ═══════════════════════════════════════════════════════════════
#  Sidebar — Dataset selection  (Date + Time)
# ═══════════════════════════════════════════════════════════════
st.sidebar.header("Dataset")
data_root = st.sidebar.text_input("Data root", value="../../testdata/")

root_path = Path(data_root)
tdms_hits = sorted(root_path.rglob("ForceCurve.tdms"))
dataset_dirs = [str(p.parent) for p in tdms_hits]

if not dataset_dirs:
    st.warning(f"No `ForceCurve.tdms` found under `{data_root}`.")
    st.stop()

dir_info = [(parse_date_time(d), d) for d in dataset_dirs]

seen_dates = []
date_to_times = {}
for (date_lbl, time_lbl), full_path in dir_info:
    if date_lbl not in date_to_times:
        seen_dates.append(date_lbl)
        date_to_times[date_lbl] = []
    date_to_times[date_lbl].append((time_lbl, full_path))

selected_date = st.sidebar.selectbox(
    "Date", seen_dates, index=len(seen_dates) - 1, key="sel_date",
)
time_options = date_to_times[selected_date]
time_labels = [t[0] for t in time_options]
selected_time_idx = st.sidebar.selectbox(
    "Time / folder", range(len(time_labels)),
    format_func=lambda i: time_labels[i],
    index=len(time_labels) - 1, key="sel_time",
)
selected_dir = time_options[selected_time_idx][1]
st.sidebar.caption(f"`{selected_dir}`")


# ═══════════════════════════════════════════════════════════════
#  Open TDMS (cached)
# ═══════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Opening TDMS …")
def open_tdms(dirpath):
    tdms_path = str(Path(dirpath) / "ForceCurve.tdms")
    tdms      = TdmsFile.open(tdms_path)
    settings  = load_afm_settings(dirpath)
    chunk     = int(settings.FC_samples)
    channels  = tdms["Forcecurve"].channels()
    ch_names  = [ch.name for ch in channels]
    total     = len(channels[0])
    n_curves  = total // chunk
    return tdms, settings, channels, ch_names, chunk, n_curves

try:
    tdms, settings, channels, ch_names, chunk, n_curves = open_tdms(
        selected_dir)
except Exception as e:
    st.error(f"Failed to open TDMS: {e}")
    st.stop()


# ═══════════════════════════════════════════════════════════════
#  Sidebar — Force-curve parameters
# ═══════════════════════════════════════════════════════════════
st.sidebar.header("Force curve")

cant_defaults = get_cantilever_defaults(settings.cantilever)

with st.sidebar.expander(
    f"Cantilever  ({settings.cantilever})", expanded=False,
):
    invols     = st.number_input("InvOLS [nm]",
                                  value=cant_defaults["invols"], step=1.0)
    k_spring   = st.number_input("k [N/m]",
                                  value=cant_defaults["k"],
                                  step=0.001, format="%.4f")
    nu_poisson = st.number_input("ν (Poisson)",
                                  value=cant_defaults["nu"], step=0.05)
    alpha_deg  = st.number_input("α [°]",
                                  value=cant_defaults["alpha"], step=0.5)

with st.sidebar.expander("Calibration (V → µm)", expanded=False):
    tip_cal = st.number_input(
        "Tip offset  [µm/V]", value=0.65, step=0.01, format="%.3f",
        help="Z tip offset → µm.  Default: 1 V = 0.65 µm.",
    )
    stage_cal = st.number_input(
        "Stage sensor  [µm/V]", value=30.0, step=1.0,
        help="Z sensor (ch 2) → µm.  Default: 1 V = 30 µm.",
    )

with st.sidebar.expander(f"TDMS channels ({len(ch_names)})"):
    for i, n in enumerate(ch_names):
        st.text(f"  [{i}]  {n}")

st.sidebar.metric("Frequency", f"{settings.frequency:.0f} Hz")
st.sidebar.metric("Total curves", n_curves)

idx = st.sidebar.slider("Force-curve index", 0, n_curves - 1, 0,
                         key="fc_idx")
cp_offset = st.sidebar.slider(
    "CP offset", -200, 200, 0, key="cp_offset",
    help="Applied to both preview and mapping.",
)
downsample = st.sidebar.slider(
    "Downsample factor", 1, 20, 1, key="ds_factor",
    help="Skip every N-th sample.  Applied to preview AND mapping.",
)


# ═══════════════════════════════════════════════════════════════
#  Sidebar — Mapping parameters
# ═══════════════════════════════════════════════════════════════
st.sidebar.header("Mapping")

disable_y_sensor = st.sidebar.checkbox(
    "Y sensor broken → use XSize/YSize from config", value=False,
)

scan_direction = st.sidebar.selectbox(
    "Scan direction",
    ["Both", "Left→Right", "Right→Left"],
    index=0,
    help="Filter scan lines by X-gradient direction.",
)

grid_size = st.sidebar.slider(
    "Grid size (N × N)", 10, 450, 50, step=5,
)

interp_method = st.sidebar.selectbox(
    "Interpolation", [
        "Nearest neighbour (KDTree)",
        "Total Variation (TV)",
        "Cosine (DCT)",
    ],
)

log_E_scale = st.sidebar.checkbox("Log scale for E map", value=False)

with st.sidebar.expander("Map display range", expanded=False):
    z_lo_in = st.number_input("Z min [µm]", value=0.0,
                               format="%.2f", key="z_lo_in")
    z_hi_in = st.number_input("Z max [µm]", value=0.0,
                               format="%.2f", key="z_hi_in",
                               help="Set both to 0 for auto range.")
    e_pct_lo = st.number_input("E percentile low [%]",
                                value=5.0, step=1.0, key="e_pct_lo")
    e_pct_hi = st.number_input("E percentile high [%]",
                                value=95.0, step=1.0, key="e_pct_hi")

# ── Export section ──
st.sidebar.header("Export")
export_path = st.sidebar.text_input("Save path", value="./plots",
                                     key="export_path")


# ═══════════════════════════════════════════════════════════════
#  Load positions  (cached)
# ═══════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def _cached_positions(path, nc, xs, ys, xsz, ysz, no_y):
    return load_positions(path, nc, xs, ys, xsz, ysz, no_y)


x_pos, y_pos, z_stage, tip_offset, xy_info = _cached_positions(
    selected_dir, n_curves,
    settings.XStep, settings.YStep,
    settings.XSize, settings.YSize,
    disable_y_sensor,
)
st.sidebar.caption(xy_info)


# ═══════════════════════════════════════════════════════════════
#  Read one force curve
# ═══════════════════════════════════════════════════════════════

def get_fc(index, ds=1):
    s, e = index * chunk, (index + 1) * chunk
    z  = np.array(channels[1][s:e])
    d  = np.array(channels[0][s:e])
    zs = np.array(channels[2][s:e])
    if ds > 1:
        z, d, zs = z[::ds], d[::ds], zs[::ds]
    return z, d, zs


z, d, zs = get_fc(idx, ds=downsample)
zm = np.argmax(z)
samples = np.arange(len(z))

try:
    cp_auto, _ = improved_CPind(z, d, skip_frac=0.10)
except Exception:
    cp_auto = len(z) // 4

cp_off_ds, _ = correct_indices_for_ds(cp_auto, cp_offset, 40, downsample)
cp = int(np.clip(cp_auto + cp_off_ds, 0, zm - 10))

invols_m = invols * 1e-9
bl_lo, bl_hi = max(cp - 5, 0), max(cp - 1, 1)
d_bl  = d - np.median(d[bl_lo:bl_hi])
F_cal = d_bl * k_spring * invols_m
delta_full, F_full = _fdelta_from_cp(z, d, cp, inv=invols, k=k_spring)
if len(F_full) > 0:
    F_full = F_full - F_full.min()


# ═══════════════════════════════════════════════════════════════
#  1 — Raw signals
# ═══════════════════════════════════════════════════════════════
st.subheader("1 — Raw signals")
if downsample > 1:
    st.caption(f"Downsample ×{downsample}  →  {len(z)} samples per curve")

fig_raw = make_subplots(rows=1, cols=2,
                        subplot_titles=("Piezo Z (tip)", "Deflection"))
fig_raw.add_trace(go.Scattergl(
    x=samples, y=z, mode="lines",
    line=dict(width=LW, color=C_APPROACH), name="Z",
), row=1, col=1)
fig_raw.add_trace(go.Scattergl(
    x=samples, y=d, mode="lines",
    line=dict(width=LW, color=C_RETRACT), name="D",
), row=1, col=2)
fig_raw.update_xaxes(title_text="Sample")
fig_raw.update_yaxes(title_text="Z [V]", row=1, col=1)
fig_raw.update_yaxes(title_text="Deflection [V]", row=1, col=2)
fig_raw.update_layout(height=300, margin=dict(t=40, b=30),
                      showlegend=False, template="plotly_dark")
st.plotly_chart(fig_raw, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
#  2 — Raw FC  |  Calibrated F–δ
# ═══════════════════════════════════════════════════════════════
st.subheader("2 — Raw force curve  &  Calibrated F vs δ")
fig_fc = make_subplots(rows=1, cols=2,
    subplot_titles=("Raw (Z vs Defl)", "F [nN] vs δ [nm]"),
    horizontal_spacing=0.1)

fig_fc.add_trace(go.Scatter(
    x=[float(z[cp])], y=[float(d[cp])], mode="markers",
    marker=dict(size=20, color=C_CP, symbol="x", line=dict(width=3)),
    name=f"CP @ {cp}",
), row=1, col=1)
fig_fc.add_trace(go.Scattergl(
    x=z[:zm], y=d[:zm], mode="lines",
    line=dict(width=LW, color=C_APPROACH), name="App",
), row=1, col=1)
fig_fc.add_trace(go.Scattergl(
    x=z[zm:], y=d[zm:], mode="lines",
    line=dict(width=LW, color=C_RETRACT), opacity=0.6, name="Ret",
), row=1, col=1)

if len(delta_full) > 2:
    fig_fc.add_trace(go.Scatter(
        x=[0], y=[0], mode="markers",
        marker=dict(size=12, color=C_CP, symbol="x", line=dict(width=3)),
        showlegend=False,
    ), row=1, col=2)
    fig_fc.add_trace(go.Scattergl(
        x=delta_full * 1e9, y=F_full * 1e9, mode="lines",
        line=dict(width=LW, color=C_APPROACH), name="F-δ",
    ), row=1, col=2)

fig_fc.update_xaxes(title_text="Z [V]", row=1, col=1)
fig_fc.update_yaxes(title_text="Deflection [V]", row=1, col=1)
fig_fc.update_xaxes(title_text="δ [nm]", row=1, col=2)
fig_fc.update_yaxes(title_text="F [nN]", row=1, col=2)
fig_fc.update_layout(height=420, margin=dict(t=40, b=30),
                     template="plotly_dark")
st.plotly_chart(fig_fc, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
#  3 — Sneddon fit
# ═══════════════════════════════════════════════════════════════
st.subheader("3 — Sneddon fit")

E_kPa = 0.0
R2_d  = 0.0
n_fit = 40

if len(delta_full) < 10:
    st.warning("Not enough data after CP for fitting.")
else:
    n_max = len(delta_full)
    n_fit = st.slider("N fit points", 10, n_max, min(40, n_max),
                       key="n_fit", help="Also used for mapping.")

    E_fit, R2_fit, _ = _sneddon_nointercept(
        delta_full[:n_fit], F_full[:n_fit],
        nu=nu_poisson, alpha=alpha_deg,
    )

    A = (np.pi * (1 - nu_poisson ** 2)) / (
        2 * np.tan(np.radians(alpha_deg)))
    geom = 1.0 / A
    F_model = (geom * E_fit * delta_full[:n_fit] ** 2
               if np.isfinite(E_fit) and E_fit > 0
               else np.zeros(n_fit))

    E_kPa = E_fit / 1e3 if np.isfinite(E_fit) else 0.0
    R2_d  = R2_fit if np.isfinite(R2_fit) else 0.0

    fig_sn = make_subplots(rows=1, cols=2,
        subplot_titles=(
            f"F-δ  ·  E = {E_kPa:.2f} kPa  ·  R² = {R2_d:.5f}",
            "Linearised √F vs δ",
        ), horizontal_spacing=0.1)

    fig_sn.add_trace(go.Scattergl(
        x=delta_full * 1e9, y=F_full * 1e9, mode="markers",
        marker=dict(size=3, color=C_ALL_PTS), name="All",
    ), row=1, col=1)
    fig_sn.add_trace(go.Scattergl(
        x=delta_full[:n_fit] * 1e9, y=F_full[:n_fit] * 1e9,
        mode="markers", marker=dict(size=5, color=C_FIT_PTS),
        name=f"First {n_fit}",
    ), row=1, col=1)
    fig_sn.add_trace(go.Scattergl(
        x=delta_full[:n_fit] * 1e9, y=F_model * 1e9, mode="lines",
        line=dict(width=3, color=C_FIT), name="Sneddon",
    ), row=1, col=1)

    sqN = np.sqrt(1e9)
    y_lin = np.sqrt(np.abs(F_full[:n_fit])) * sqN
    d_nm  = delta_full[:n_fit] * 1e9
    fig_sn.add_trace(go.Scattergl(
        x=d_nm, y=y_lin, mode="markers",
        marker=dict(size=5, color=C_FIT_PTS), name="Data",
    ), row=1, col=2)
    if np.isfinite(E_fit) and E_fit > 0:
        m_lin = np.sqrt(E_fit / A)
        fig_sn.add_trace(go.Scattergl(
            x=d_nm, y=m_lin * delta_full[:n_fit] * sqN,
            mode="lines", line=dict(width=3, color=C_FIT), name="Fit",
        ), row=1, col=2)

    fig_sn.update_xaxes(title_text="δ [nm]")
    fig_sn.update_yaxes(title_text="F [nN]", row=1, col=1)
    fig_sn.update_yaxes(title_text="√F [√nN]", row=1, col=2)
    fig_sn.update_layout(height=420, margin=dict(t=50, b=30),
                         template="plotly_dark")
    st.plotly_chart(fig_sn, use_container_width=True)

    st.info(
        f"CP: **{cp}** (auto {cp_auto} + offset)  ·  "
        f"N: **{n_fit}**  ·  E = **{E_kPa:.2f} kPa**  ·  "
        f"R² = **{R2_d:.5f}**  ·  DS = **×{downsample}**"
    )


# ═══════════════════════════════════════════════════════════════
#  Map renderer  (vertical layout, correct aspect ratio)
# ═══════════════════════════════════════════════════════════════

def render_maps(cx_um, cy_um, topo_map, E_map_kPa, R2_map,
                z_range, e_range_pct, log_e=False):
    """
    Draw topography (top) and E (bottom) as separate full-width maps
    with physically correct aspect ratio.
    """
    # --- Z range ---
    z_lo_auto = float(np.nanmin(topo_map))
    z_hi_auto = float(np.nanmax(topo_map))
    if z_range[0] == 0 and z_range[1] == 0:
        zmin, zmax = z_lo_auto, z_hi_auto
    else:
        zmin, zmax = z_range

    # --- E range from percentiles ---
    valid_E = E_map_kPa[E_map_kPa > 0]
    if len(valid_E) > 0:
        e_lo = float(np.nanpercentile(valid_E, e_range_pct[0]))
        e_hi = float(np.nanpercentile(valid_E, e_range_pct[1]))
    else:
        e_lo, e_hi = 0.0, 1.0

    # --- Aspect ratio from physical coordinates ---
    x_span = float(cx_um[-1] - cx_um[0]) if len(cx_um) > 1 else 1.0
    y_span = float(cy_um[-1] - cy_um[0]) if len(cy_um) > 1 else 1.0
    # plotly scaleanchor forces equal scaling; compute height to match
    map_width = 700
    map_height = max(int(map_width * y_span / max(x_span, 1e-6)), 200)
    map_height = min(map_height, 800)

    cbar = dict(thickness=15, len=0.85)

    # --- E data: optional log ---
    if log_e:
        E_display = np.where(E_map_kPa > 0,
                              np.log10(E_map_kPa), np.nan)
        e_lo_d = np.log10(e_lo) if e_lo > 0 else 0
        e_hi_d = np.log10(e_hi) if e_hi > 0 else 1
        e_label = "log₁₀(E [kPa])"
    else:
        E_display = E_map_kPa
        e_lo_d, e_hi_d = e_lo, e_hi
        e_label = "E [kPa]"

    # ── Topography ──
    fig_topo = go.Figure(go.Heatmap(
        z=topo_map, x=cx_um, y=cy_um, colorscale="Viridis",
        zmin=zmin, zmax=zmax,
        colorbar={**cbar, "title": dict(text="Z [µm]", side="right")},
    ))
    fig_topo.update_layout(
        title="Topography",
        xaxis=dict(title="X [µm]", scaleanchor="y", scaleratio=1,
                   constrain="domain"),
        yaxis=dict(title="Y [µm]", constrain="domain"),
        height=map_height + 80, width=map_width + 120,
        margin=dict(t=50, b=50, l=70, r=30),
        template="plotly_dark",
    )
    st.plotly_chart(fig_topo, use_container_width=True)

    # ── Young's modulus ──
    fig_e = go.Figure(go.Heatmap(
        z=E_display, x=cx_um, y=cy_um, colorscale="Viridis",
        zmin=e_lo_d, zmax=e_hi_d,
        colorbar={**cbar, "title": dict(text=e_label, side="right")},
    ))
    fig_e.update_layout(
        title="Young's modulus E" + ("  (log scale)" if log_e else ""),
        xaxis=dict(title="X [µm]", scaleanchor="y", scaleratio=1,
                   constrain="domain"),
        yaxis=dict(title="Y [µm]", constrain="domain"),
        height=map_height + 80, width=map_width + 120,
        margin=dict(t=50, b=50, l=70, r=30),
        template="plotly_dark",
    )
    st.plotly_chart(fig_e, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
#  Matplotlib export  (publication quality)
# ═══════════════════════════════════════════════════════════════

def export_all_plots(
    save_dir, freq_hz,
    # FC data
    z_fc, d_fc, zm_fc, cp_fc, delta_fc, F_fc, n_fit_fc,
    E_kPa_fc, R2_fc,
    # Map data
    cx_um, cy_um, topo_map, E_map_kPa, R2_map,
    z_range, e_range_pct, log_e,
    # params
    inv, k, nu, alpha, ds,
):
    """Save all plots as publication-quality matplotlib figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # --- Publication defaults ---
    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
    })

    saved = []

    # ─────────── 1. Raw signals ───────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
    samples_fc = np.arange(len(z_fc))
    ax1.plot(samples_fc, z_fc, lw=1.2, color="#0088FF")
    ax1.set_xlabel("Sample index")
    ax1.set_ylabel("Z piezo [V]")
    ax1.set_title("(a) Tip piezo signal")
    ax2.plot(samples_fc, d_fc, lw=1.2, color="#FF3366")
    ax2.set_xlabel("Sample index")
    ax2.set_ylabel("Deflection [V]")
    ax2.set_title("(b) Cantilever deflection")
    fig.suptitle(
        f"Raw force-curve signals  —  "
        f"curve #{st.session_state.get('fc_idx', 0)}, "
        f"f = {freq_hz:.0f} Hz, DS = ×{ds}",
        fontsize=14, y=1.02,
    )
    plt.tight_layout()
    p = save_dir / "01_raw_signals.png"
    fig.savefig(str(p))
    plt.close(fig)
    saved.append(p.name)

    # ─────────── 2. Raw FC + F-δ ───────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(z_fc[:zm_fc], d_fc[:zm_fc], lw=1.2, color="#0088FF",
             label="Approach")
    ax1.plot(z_fc[zm_fc:], d_fc[zm_fc:], lw=1.0, color="#FF3366",
             alpha=0.6, label="Retract")
    ax1.plot(z_fc[cp_fc], d_fc[cp_fc], "x", ms=12, mew=3,
             color="red", label=f"CP @ {cp_fc}")
    ax1.set_xlabel("Z piezo [V]")
    ax1.set_ylabel("Deflection [V]")
    ax1.set_title("(a) Force curve (raw)")
    ax1.legend(fontsize=10)

    if len(delta_fc) > 2:
        ax2.plot(delta_fc * 1e9, F_fc * 1e9, lw=1.2, color="#0088FF")
        ax2.plot(0, 0, "x", ms=10, mew=3, color="red")
        ax2.set_xlabel("Indentation δ [nm]")
        ax2.set_ylabel("Force F [nN]")
        ax2.set_title("(b) Calibrated F–δ curve")
    fig.suptitle(
        f"Force curve & indentation  —  "
        f"InvOLS = {inv:.0f} nm, k = {k:.4f} N/m",
        fontsize=14, y=1.02,
    )
    plt.tight_layout()
    p = save_dir / "02_force_curve.png"
    fig.savefig(str(p))
    plt.close(fig)
    saved.append(p.name)

    # ─────────── 3. Sneddon fit ───────────
    if len(delta_fc) >= 10 and E_kPa_fc > 0:
        A_s = (np.pi * (1 - nu**2)) / (2 * np.tan(np.radians(alpha)))
        geom = 1.0 / A_s
        E_Pa = E_kPa_fc * 1e3
        F_model = geom * E_Pa * delta_fc[:n_fit_fc]**2

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

        ax1.plot(delta_fc * 1e9, F_fc * 1e9, "o", ms=2,
                 color="gray", label="All data", zorder=1)
        ax1.plot(delta_fc[:n_fit_fc] * 1e9, F_fc[:n_fit_fc] * 1e9,
                 "o", ms=4, color="#00CCFF", label=f"First {n_fit_fc} pts",
                 zorder=2)
        ax1.plot(delta_fc[:n_fit_fc] * 1e9, F_model * 1e9,
                 "-", lw=2.5, color="#FFD700", label="Sneddon fit", zorder=3)
        ax1.set_xlabel("Indentation δ [nm]")
        ax1.set_ylabel("Force F [nN]")
        ax1.set_title(
            f"(a) Sneddon fit: E = {E_kPa_fc:.2f} kPa, R² = {R2_fc:.5f}")
        ax1.legend(fontsize=9)

        sqN = np.sqrt(1e9)
        y_lin = np.sqrt(np.abs(F_fc[:n_fit_fc])) * sqN
        d_nm = delta_fc[:n_fit_fc] * 1e9
        m_lin = np.sqrt(E_Pa / A_s)

        ax2.plot(d_nm, y_lin, "o", ms=4, color="#00CCFF", label="Data")
        ax2.plot(d_nm, m_lin * delta_fc[:n_fit_fc] * sqN,
                 "-", lw=2.5, color="#FFD700", label="Linear fit")
        ax2.set_xlabel("Indentation δ [nm]")
        ax2.set_ylabel("√F  [√nN]")
        ax2.set_title("(b) Linearised Sneddon (√F vs δ)")
        ax2.legend(fontsize=9)

        fig.suptitle(
            f"Sneddon contact-mechanics fit  —  "
            f"ν = {nu}, α = {alpha}°, N = {n_fit_fc}",
            fontsize=14, y=1.02,
        )
        plt.tight_layout()
        p = save_dir / "03_sneddon_fit.png"
        fig.savefig(str(p))
        plt.close(fig)
        saved.append(p.name)

    # ─────────── 4 & 5. Maps ───────────
    if topo_map is not None and cx_um is not None:
        x_span = float(cx_um[-1] - cx_um[0]) if len(cx_um) > 1 else 1.0
        y_span = float(cy_um[-1] - cy_um[0]) if len(cy_um) > 1 else 1.0
        aspect = y_span / max(x_span, 1e-6)

        # Scale figure so the narrow axis is ≥ 3 inches
        fig_w = 6.0
        fig_h = max(fig_w * aspect, 3.0)
        if fig_h > 10:
            fig_h = 10.0
            fig_w = fig_h / aspect

        extent = [float(cx_um[0]), float(cx_um[-1]),
                  float(cy_um[0]), float(cy_um[-1])]

        z_lo_auto = float(np.nanmin(topo_map))
        z_hi_auto = float(np.nanmax(topo_map))
        zmin = z_range[0] if z_range[0] != 0 or z_range[1] != 0 else z_lo_auto
        zmax = z_range[1] if z_range[0] != 0 or z_range[1] != 0 else z_hi_auto

        valid_E = E_map_kPa[E_map_kPa > 0]
        if len(valid_E) > 0:
            e_lo = float(np.nanpercentile(valid_E, e_range_pct[0]))
            e_hi = float(np.nanpercentile(valid_E, e_range_pct[1]))
        else:
            e_lo, e_hi = 0.01, 1.0

        # ── 4. Topography ──
        fig, ax = plt.subplots(figsize=(fig_w + 1.5, fig_h))
        im = ax.imshow(
            topo_map, origin="lower", extent=extent, aspect="equal",
            cmap="viridis", vmin=zmin, vmax=zmax,
        )
        ax.set_xlabel("X [µm]")
        ax.set_ylabel("Y [µm]")
        ax.set_title(
            f"Surface topography  —  "
            f"f = {freq_hz:.0f} Hz, grid {topo_map.shape[1]}×{topo_map.shape[0]}",
        )
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.12)
        cb = plt.colorbar(im, cax=cax)
        cb.set_label("Height Z [µm]", fontsize=13)
        plt.tight_layout()
        p = save_dir / "04_topography.png"
        fig.savefig(str(p))
        p2 = save_dir / "04_topography.pdf"
        fig.savefig(str(p2))
        plt.close(fig)
        saved.extend([p.name, p2.name])

        # ── 5. Young's modulus ──
        fig, ax = plt.subplots(figsize=(fig_w + 1.5, fig_h))
        if log_e:
            from matplotlib.colors import LogNorm
            norm = LogNorm(vmin=max(e_lo, 1e-3), vmax=e_hi)
            im = ax.imshow(
                np.clip(E_map_kPa, max(e_lo, 1e-3), None),
                origin="lower", extent=extent, aspect="equal",
                cmap="viridis", norm=norm,
            )
            cb_label = "E [kPa]  (log scale)"
        else:
            im = ax.imshow(
                E_map_kPa, origin="lower", extent=extent, aspect="equal",
                cmap="viridis", vmin=e_lo, vmax=e_hi,
            )
            cb_label = "E [kPa]"
        ax.set_xlabel("X [µm]")
        ax.set_ylabel("Y [µm]")
        ax.set_title(
            f"Young's modulus (Sneddon)  —  "
            f"f = {freq_hz:.0f} Hz, N = {n_fit_fc}",
        )
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.12)
        cb = plt.colorbar(im, cax=cax)
        cb.set_label(cb_label, fontsize=13)
        plt.tight_layout()
        p = save_dir / "05_youngs_modulus.png"
        fig.savefig(str(p))
        p2 = save_dir / "05_youngs_modulus.pdf"
        fig.savefig(str(p2))
        plt.close(fig)
        saved.extend([p.name, p2.name])

        # ── 6. R² map ──
        fig, ax = plt.subplots(figsize=(fig_w + 1.5, fig_h))
        im = ax.imshow(
            R2_map, origin="lower", extent=extent, aspect="equal",
            cmap="RdYlGn", vmin=0.8, vmax=1.0,
        )
        ax.set_xlabel("X [µm]")
        ax.set_ylabel("Y [µm]")
        ax.set_title(
            f"Sneddon fit quality R²  —  "
            f"f = {freq_hz:.0f} Hz",
        )
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.12)
        cb = plt.colorbar(im, cax=cax)
        cb.set_label("R²", fontsize=13)
        plt.tight_layout()
        p = save_dir / "06_R2_map.png"
        fig.savefig(str(p))
        plt.close(fig)
        saved.append(p.name)

    return saved


# ═══════════════════════════════════════════════════════════════
#  4 — Mapping
# ═══════════════════════════════════════════════════════════════
st.divider()
st.subheader("4 — Topography & E maps")

cp_off_full = st.session_state.get("cp_offset", 0)
n_fit_full  = st.session_state.get("n_fit", 40)
ds          = st.session_state.get("ds_factor", 1)

cx, cy, idx_grid, gnx, gny, active_mask = build_sampling_grid(
    x_pos, y_pos, grid_size, scan_dir=scan_direction,
)
unique_idx = np.unique(idx_grid)

n_active = int(active_mask.sum())
st.write(
    f"Grid **{gnx}×{gny}** → **{len(unique_idx)}** unique curves "
    f"(of {n_active} active / {n_curves} total)  ·  "
    f"DS = **×{ds}**  ·  Interp: **{interp_method}**  ·  "
    f"Scan: **{scan_direction}**"
)

dir_name = Path(selected_dir).resolve().name
out_root = Path("tmp_processed")
out_dir  = out_root / dir_name
npz_path = out_dir / "maps.npz"

z_range  = (z_lo_in, z_hi_in)
e_range  = (e_pct_lo, e_pct_hi)

run_processing = st.button("▶ Process grid", type="primary")

if run_processing:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cp_off_ds_map, n_fit_ds_map = correct_indices_for_ds(
        0, cp_off_full, n_fit_full, ds,
    )

    all_z  = np.array(channels[1][:])
    all_d  = np.array(channels[0][:])
    all_zs = np.array(channels[2][:])

    work_items = []
    for ci in unique_idx:
        ci = int(ci)
        s, e = ci * chunk, (ci + 1) * chunk
        z_i  = all_z[s:e]
        d_i  = all_d[s:e]
        zs_i = all_zs[s:e]
        if ds > 1:
            z_i, d_i, zs_i = z_i[::ds], d_i[::ds], zs_i[::ds]

        tip_off_val = (float(tip_offset[ci])
                       if tip_offset is not None else None)

        work_items.append((
            ci, z_i.copy(), d_i.copy(), zs_i.copy(),
            cp_off_ds_map, n_fit_ds_map,
            invols, k_spring, nu_poisson, alpha_deg,
            tip_off_val, tip_cal, stage_cal,
        ))

    progress = st.progress(0, text="Processing …")
    n_todo = len(work_items)

    E_sparse    = {}
    topo_sparse = {}
    R2_sparse   = {}

    if n_todo < 50:
        for count, item in enumerate(work_items):
            ci_r, E_val, topo_val, R2_val = process_single_curve(item)
            E_sparse[ci_r]    = E_val
            topo_sparse[ci_r] = topo_val
            R2_sparse[ci_r]   = R2_val
            if count % max(n_todo // 20, 1) == 0:
                progress.progress((count + 1) / n_todo,
                                  text=f"Curve {count+1}/{n_todo}")
    else:
        n_workers = min(8, max(1, n_todo // 4))
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(process_single_curve, item): i
                       for i, item in enumerate(work_items)}
            done_count = 0
            for future in as_completed(futures):
                ci_r, E_val, topo_val, R2_val = future.result()
                E_sparse[ci_r]    = E_val
                topo_sparse[ci_r] = topo_val
                R2_sparse[ci_r]   = R2_val
                done_count += 1
                if done_count % max(n_todo // 50, 1) == 0:
                    progress.progress(
                        done_count / n_todo,
                        text=f"Curve {done_count}/{n_todo}",
                    )

    progress.progress(1.0, text="Done ✓")

    E_grid    = np.full((gny, gnx), np.nan)
    topo_grid = np.full((gny, gnx), np.nan)
    R2_grid   = np.full((gny, gnx), np.nan)

    for iy in range(gny):
        for ix in range(gnx):
            ci = idx_grid[iy, ix]
            E_grid[iy, ix]    = E_sparse.get(ci, np.nan)
            topo_grid[iy, ix] = topo_sparse.get(ci, np.nan)
            R2_grid[iy, ix]   = R2_sparse.get(ci, np.nan)

    valid_E    = np.isfinite(E_grid)
    valid_topo = np.isfinite(topo_grid)
    valid_R2   = np.isfinite(R2_grid)

    st.write(f"Valid grid cells: **{valid_E.sum()}** / {gnx * gny}")

    E_final    = apply_interp(E_grid,    valid_E,    interp_method, gny, gnx)
    topo_final = apply_interp(topo_grid, valid_topo, interp_method, gny, gnx)
    R2_final   = apply_interp(R2_grid,   valid_R2,   interp_method, gny, gnx)

    render_maps(cx, cy, topo_final, E_final / 1e3, R2_final,
                z_range, e_range, log_e=log_E_scale)

    np.savez_compressed(
        str(npz_path),
        E_grid=E_final, topo_grid=topo_final, R2_grid=R2_final,
        cx_um=cx, cy_um=cy,
        x_pos=x_pos, y_pos=y_pos,
        idx_grid=idx_grid,
        cp_offset=cp_off_full, n_fit=n_fit_full,
        downsample=ds, grid_size=grid_size,
        interp_method=interp_method,
        invols=invols, k=k_spring, nu=nu_poisson, alpha=alpha_deg,
        frequency=settings.frequency,
        tip_cal=tip_cal, stage_cal=stage_cal,
        scan_direction=scan_direction,
    )
    st.success(f"Saved → `{out_dir}`")


# --- Show cached results ---
if npz_path.exists() and not run_processing:
    st.caption(f"Loaded cached results from `{npz_path}`")
    prev = np.load(str(npz_path), allow_pickle=True)
    render_maps(
        prev["cx_um"], prev["cy_um"],
        prev["topo_grid"], prev["E_grid"] / 1e3, prev["R2_grid"],
        z_range, e_range, log_e=log_E_scale,
    )
    sd_label = (str(prev["scan_direction"])
                if "scan_direction" in prev else "Both")
    st.caption(
        f"Grid {prev['grid_size']}  ·  Interp: {prev['interp_method']}  ·  "
        f"CP offset={prev['cp_offset']}  ·  N fit={prev['n_fit']}  ·  "
        f"DS=×{prev['downsample']}  ·  freq={prev['frequency']:.0f} Hz  ·  "
        f"Scan: {sd_label}"
    )


# ═══════════════════════════════════════════════════════════════
#  5 — Export all plots
# ═══════════════════════════════════════════════════════════════
st.divider()
st.subheader("5 — Export plots")

# Determine if map data is available
map_data_available = npz_path.exists()

if st.button("📄 Export all plots (matplotlib)", type="secondary"):
    if map_data_available:
        prev = np.load(str(npz_path), allow_pickle=True)
        topo_exp   = prev["topo_grid"]
        E_exp_kPa  = prev["E_grid"] / 1e3
        R2_exp     = prev["R2_grid"]
        cx_exp     = prev["cx_um"]
        cy_exp     = prev["cy_um"]
    else:
        topo_exp = E_exp_kPa = R2_exp = cx_exp = cy_exp = None

    with st.spinner("Generating publication figures …"):
        saved = export_all_plots(
            save_dir=export_path,
            freq_hz=settings.frequency,
            z_fc=z, d_fc=d, zm_fc=zm, cp_fc=cp,
            delta_fc=delta_full, F_fc=F_full,
            n_fit_fc=n_fit, E_kPa_fc=E_kPa, R2_fc=R2_d,
            cx_um=cx_exp, cy_um=cy_exp,
            topo_map=topo_exp, E_map_kPa=E_exp_kPa, R2_map=R2_exp,
            z_range=z_range, e_range_pct=e_range, log_e=log_E_scale,
            inv=invols, k=k_spring, nu=nu_poisson, alpha=alpha_deg,
            ds=downsample,
        )
    st.success(f"Saved **{len(saved)}** files to `{export_path}/`:")
    for fname in saved:
        st.text(f"  • {fname}")
elif not map_data_available:
    st.caption("Process the grid first to include map exports.")
