# AFM Force-Curve Analyser

Streamlit app for interactive AFM force-curve analysis, contact-point refinement, Sneddon fitting, and batch mapping of topography + Young's modulus.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

### Expected data layout

```
data/
  data/
    <timestamp>/
      ForceCurve.tdms
      config.txt
```

The app uses `glob` to auto-discover every directory containing `ForceCurve.tdms` under the root path, and defaults to the most recent (last) one.

## Features

| Tab | Feature |
|-----|---------|
| **Explore** | Raw signals (Z, deflection), raw force curve, calibrated force curve with auto-detected contact point, CP offset slider, Sneddon fit with adjustable N |
| **Mapping** | Batch-process all curves using memorised CP offset and N, produce topography / E / R² maps, save to `tmp_processed/<dir_name>/` |

### Sidebar controls

- **InvOLS / k / ν / α** — cantilever calibration
- **Y sensor broken** — substitutes X scan range for Y when the Y sensor is faulty
- **Downsample factor** — skip points in each curve during batch mapping for speed
