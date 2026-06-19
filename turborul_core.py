"""
turborul_core — single source of truth for the C-MAPSS FD001 RUL pipeline pieces
that BOTH the artifact-export script and the TurboRUL Streamlit app depend on.

Every function here is copied verbatim (only parameterised, not changed) from the locked
modelling notebook `cmapss_rul.ipynb` so the app can never silently drift from the model that
was actually trained and reported. Nothing here is new modelling — it is the same leakage-safe
M2 trajectory pipeline, factored out so there is exactly one definition of it.

Locked decisions reproduced here (see CLAUDE.md):
  - RUL = max_cycle - current_cycle, clipped to RUL_CAP (125).
  - Zero-variance sensors decided on the TRAIN split only.
  - Engine-level 80/20 split, seed 42 (no engine in two splits).
  - M2 features: per-engine CAUSAL rolling mean/std + drift-from-first-cycle, K_WIN=5,
    over the useful sensors only -> 60 features. Scaler fit on TRAIN rows only.
"""
import os
import numpy as np
import pandas as pd

# ---- locked global constants (Check-in 2) ----
RNG = 42
RUL_CAP = 125
K_WIN = 5

COLS = ['unit', 'cycle', 'op1', 'op2', 'op3'] + [f's{i}' for i in range(1, 22)]
SENSOR_COLS = [f's{i}' for i in range(1, 22)]

# Physical meaning of the 21 C-MAPSS sensor channels (symbol, description with units).
# Source: Saxena & Goebel, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure
# Simulation", PHM 2008 — the paper referenced by CMAPSSData/readme.txt.
SENSOR_INFO = {
    's1':  ('T2',        'Total temperature at fan inlet (°R)'),
    's2':  ('T24',       'Total temperature at LPC outlet (°R)'),
    's3':  ('T30',       'Total temperature at HPC outlet (°R)'),
    's4':  ('T50',       'Total temperature at LPT outlet (°R)'),
    's5':  ('P2',        'Pressure at fan inlet (psia)'),
    's6':  ('P15',       'Total pressure in bypass-duct (psia)'),
    's7':  ('P30',       'Total pressure at HPC outlet (psia)'),
    's8':  ('Nf',        'Physical fan speed (rpm)'),
    's9':  ('Nc',        'Physical core speed (rpm)'),
    's10': ('epr',       'Engine pressure ratio P50/P2'),
    's11': ('Ps30',      'Static pressure at HPC outlet (psia)'),
    's12': ('phi',       'Ratio of fuel flow to Ps30 (pps/psi)'),
    's13': ('NRf',       'Corrected fan speed (rpm)'),
    's14': ('NRc',       'Corrected core speed (rpm)'),
    's15': ('BPR',       'Bypass ratio'),
    's16': ('farB',      'Burner fuel-air ratio'),
    's17': ('htBleed',   'Bleed enthalpy'),
    's18': ('Nf_dmd',    'Demanded fan speed (rpm)'),
    's19': ('PCNfR_dmd', 'Demanded corrected fan speed (rpm)'),
    's20': ('W31',       'HPT coolant bleed (lbm/s)'),
    's21': ('W32',       'LPT coolant bleed (lbm/s)'),
}

# How M2's feature-name suffixes read in plain English.
_FEATURE_SUFFIX = {'now': 'raw value', 'drift': 'drift from cycle 1'}


def sensor_symbol(s):
    """'s4' -> 'T50' (falls back to the raw column name if unknown)."""
    return SENSOR_INFO.get(s, (s, ''))[0]


def sensor_desc(s):
    """'s4' -> 'Total temperature at LPT outlet (°R)'."""
    return SENSOR_INFO.get(s, ('', ''))[1]


def sensor_label(s):
    """'s4' -> 's4 · T50' for compact legends/tables."""
    sym = sensor_symbol(s)
    return f'{s} · {sym}' if sym and sym != s else s


def feature_label(feat):
    """M2 feature name -> readable label, e.g. 's4_mean5' -> 'T50 · 5-cyc mean (s4)'."""
    import re
    m = re.match(r'^(s\d+)_(.+)$', feat)
    if not m:
        return feat
    s, suffix = m.group(1), m.group(2)
    rm = re.match(r'^(mean|std)(\d+)$', suffix)
    if rm:
        readable = f'{rm.group(2)}-cyc {"mean" if rm.group(1) == "mean" else "std"}'
    else:
        readable = _FEATURE_SUFFIX.get(suffix, suffix)
    return f'{sensor_symbol(s)} · {readable} ({s})'


def load(path):
    """Read a C-MAPSS .txt file. sep=r'\\s+' absorbs the trailing space on each line."""
    return pd.read_csv(path, sep=r'\s+', header=None, names=COLS)


def add_rul(df):
    """Construct the capped piecewise-linear RUL label in place and return df."""
    max_cycle = df.groupby('unit')['cycle'].transform('max')
    df['RUL'] = (max_cycle - df['cycle']).clip(upper=RUL_CAP)
    return df


def engine_split(train, rng_seed=RNG, val_frac=0.2):
    """Engine-level (NOT row-level) train/val split, seed 42 — no engine in both sets.
    Returns (tr_df, va_df, tr_units, val_units)."""
    units = train['unit'].unique()
    rng = np.random.RandomState(rng_seed)
    rng.shuffle(units)
    n_val = int(val_frac * len(units))
    val_units = set(units[:n_val])
    tr_units = set(units[n_val:])
    tr = train[train['unit'].isin(tr_units)].copy()
    va = train[train['unit'].isin(val_units)].copy()
    return tr, va, tr_units, val_units


def useful_sensors(tr, eps=1e-6):
    """Zero-variance sensors decided on the TRAIN split only -> (useful, dropped)."""
    std_tr = tr[SENSOR_COLS].std()
    dropped = std_tr[std_tr < eps].index.tolist()
    useful = [s for s in SENSOR_COLS if s not in dropped]
    return useful, dropped


def traj_matrix(df, useful, k=K_WIN):
    """M2 trajectory features — per-engine, CAUSAL (own past/present only) -> leakage-safe.

    Verbatim from the notebook's `traj_matrix`, with `useful` passed in rather than closed over.
    Returns (d, X): d is df re-sorted by (unit, cycle); X is the 60-column feature frame whose
    rows align with d. Column order is *_now, *_mean{k}, *_std{k}, *_drift for each useful sensor.
    """
    d = df.sort_values(['unit', 'cycle'])
    g = d.groupby('unit')[useful]
    rmean = g.rolling(k, min_periods=1).mean().reset_index(level=0, drop=True).reindex(d.index)
    rstd = g.rolling(k, min_periods=1).std().reset_index(level=0, drop=True).reindex(d.index).fillna(0.0)
    drift = d[useful] - d.groupby('unit')[useful].transform('first')
    X = pd.concat([d[useful].add_suffix('_now'),
                   rmean.add_suffix(f'_mean{k}'),
                   rstd.add_suffix(f'_std{k}'),
                   drift.add_suffix('_drift')], axis=1)
    return d, X


def conformal_q(scores, alpha):
    """Finite-sample split-conformal half-width: the ceil((n+1)(1-alpha))-th smallest score.
    Verbatim from the notebook's STRETCH-C section."""
    n = len(scores)
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(np.sort(scores)[k - 1])


def nasa_score(y_true, y_pred):
    """Asymmetric C-MAPSS score: late predictions (under-estimating risk) penalised harder."""
    d = y_pred - y_true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def default_data_dir():
    return os.environ.get('DATA_DIR', './CMAPSSData')
