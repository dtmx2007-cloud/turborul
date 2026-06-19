"""
export_artifacts.py — reproduce the locked, leakage-safe M2 trajectory pipeline and freeze it
into ./artifacts/ for the TurboRUL Streamlit app to load.

This introduces NO new modelling. It re-runs the exact M2 path from `cmapss_rul.ipynb`
(via turborul_core), reproduces the reported numbers (M2 val ~12.09 / test ~14.09), and then
pickles the trained RandomForest + its trajectory-feature scaler, plus small JSON sidecars:
  - conformal q calibrated on M2 VALIDATION residuals (the model whose interval is shown),
  - the at-risk precision/recall sweep computed on VALIDATION (row-level, the locked VAL protocol),
  - global feature importances.

Run:  python export_artifacts.py
"""
import os
import sys
import json
import numpy as np
import joblib
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, confusion_matrix

import turborul_core as core

DATA_DIR = core.default_data_dir()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'artifacts')
os.makedirs(OUT, exist_ok=True)


def rmse(a, b):
    return float(mean_squared_error(a, b) ** 0.5)


# ---- 1. load + label + leakage-safe split (seed 42), useful sensors on TRAIN only ----
train = core.add_rul(core.load(os.path.join(DATA_DIR, 'train_FD001.txt')))
test = core.load(os.path.join(DATA_DIR, 'test_FD001.txt'))
import pandas as pd
test_rul = pd.read_csv(os.path.join(DATA_DIR, 'RUL_FD001.txt'), header=None, names=['RUL']).values.ravel()

tr, va, tr_units, val_units = core.engine_split(train)
useful, dropped = core.useful_sensors(tr)
print(f'engines: train {len(tr_units)}  val {len(val_units)} | useful {len(useful)} | dropped {dropped}')

# ---- 2. M2 trajectory features (causal) + scaler fit on TRAIN rows only ----
d_tr, Xtr = core.traj_matrix(tr, useful)
d_va, Xva = core.traj_matrix(va, useful)
d_te, Xte_all = core.traj_matrix(test, useful)
feat_names = list(Xtr.columns)

sc2 = StandardScaler().fit(Xtr.values)
Xtr_s = sc2.transform(Xtr.values)
Xva_s = sc2.transform(Xva.values)
ytr2 = d_tr['RUL'].values
yv2 = d_va['RUL'].values

last2 = d_te.groupby('unit').tail(1).sort_values('unit')
Xte_s = sc2.transform(Xte_all.loc[last2.index].values)
yt_test = np.clip(test_rul, 0, core.RUL_CAP)

# ---- 3. fit M2 and reproduce the reported metrics ----
rf2 = RandomForestRegressor(n_estimators=200, max_depth=12, n_jobs=-1,
                            random_state=core.RNG).fit(Xtr_s, ytr2)
pv2 = np.clip(rf2.predict(Xva_s), 0, core.RUL_CAP)
pt2 = np.clip(rf2.predict(Xte_s), 0, core.RUL_CAP)

m2_val_rmse, m2_test_rmse = rmse(yv2, pv2), rmse(yt_test, pt2)
print('\n=== M2 trajectory RF (this run) ===')
print(f'  val  RMSE {m2_val_rmse:6.2f}  MAE {mean_absolute_error(yv2, pv2):5.2f}  NASA {core.nasa_score(yv2, pv2):10.1f}')
print(f'  test RMSE {m2_test_rmse:6.2f}  MAE {mean_absolute_error(yt_test, pt2):5.2f}  NASA {core.nasa_score(yt_test, pt2):10.1f}')

repro_ok = abs(m2_val_rmse - 12.09) <= 0.5 and abs(m2_test_rmse - 14.09) <= 0.5
print(f'  reproduces locked M2 (val~12.09 / test~14.09 within 0.5): {repro_ok}')
if not repro_ok:
    print('  WARNING: M2 did not reproduce — NOT writing artifacts.', file=sys.stderr)
    sys.exit(1)

# ---- 4. conformal q on M2 VALIDATION residuals (row-level, all held-out val cycles) ----
# NOTE: the notebook's STRETCH-C section wrapped M1; the app shows M2's prediction, so its
# interval must be calibrated on M2's own residuals (same conformal_q finite-sample method).
val_res = np.abs(yv2 - pv2)
conformal = {}
print('\n=== M2 split-conformal half-widths (q from M2 val residuals only) ===')
for a, key in [(0.10, '0.90'), (0.20, '0.80')]:
    q = core.conformal_q(val_res, a)
    # realised coverage on the same val rows (sanity only; test never used to pick q)
    lo = np.clip(pv2 - q, 0, core.RUL_CAP); hi = np.clip(pv2 + q, 0, core.RUL_CAP)
    cov_val = float(np.mean((yv2 >= lo) & (yv2 <= hi)))
    lo_t = np.clip(pt2 - q, 0, core.RUL_CAP); hi_t = np.clip(pt2 + q, 0, core.RUL_CAP)
    cov_test = float(np.mean((yt_test >= lo_t) & (yt_test <= hi_t)))
    conformal[key] = {'q': q, 'val_coverage': cov_val, 'test_coverage': cov_test}
    print(f'  {key}: q={q:5.1f}  val cov {100*cov_val:4.1f}%  test cov {100*cov_test:4.1f}%')

# ---- 5. at-risk precision/recall/F1 sweep on VALIDATION (row-level VAL protocol) ----
# true label = RUL<=30; flag when predicted RUL <= tau. Reported on VALIDATION so the operating
# point is chosen without ever touching the official test set.
y_true_val = (yv2 <= 30).astype(int)
sweep = []
print('\n=== At-risk sweep on VALIDATION (true RUL<=30) ===')
print(f"{'tau':>4s} {'TN':>5s} {'FP':>4s} {'FN':>4s} {'TP':>4s} {'prec':>6s} {'recall':>7s} {'F1':>5s}")
for tau in [30, 35, 40]:
    yp = (pv2 <= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_val, yp, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    sweep.append({'tau': tau, 'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
                  'precision': round(prec, 4), 'recall': round(rec, 4), 'f1': round(f1, 4)})
    print(f'{tau:>4d} {tn:>5d} {fp:>4d} {fn:>4d} {tp:>4d} {prec:>6.3f} {rec:>7.3f} {f1:>5.3f}')

# ---- 6. feature importances ----
imp = sorted(zip(feat_names, rf2.feature_importances_.tolist()), key=lambda t: -t[1])

# ---- 7. write artifacts ----
joblib.dump(rf2, os.path.join(OUT, 'm2_rf.pkl'), compress=3)  # compress: RF pickles shrink ~3-4x
joblib.dump(sc2, os.path.join(OUT, 'scaler.pkl'))

config = {
    'useful': useful, 'dropped': dropped, 'K_WIN': core.K_WIN, 'RUL_CAP': core.RUL_CAP,
    'RNG': core.RNG, 'feature_names': feat_names, 'n_features': len(feat_names),
    'versions': {'python': sys.version.split()[0], 'numpy': np.__version__,
                 'pandas': pd.__version__, 'sklearn': sklearn.__version__,
                 'joblib': joblib.__version__},
}
json.dump(config, open(os.path.join(OUT, 'config.json'), 'w'), indent=2)
json.dump(conformal, open(os.path.join(OUT, 'conformal.json'), 'w'), indent=2)
json.dump({'default_tau': 35, 'protocol': 'validation row-level (all cycles of held-out engines)',
           'true_label': 'RUL<=30', 'sweep': sweep},
          open(os.path.join(OUT, 'operating_point.json'), 'w'), indent=2)
json.dump({'importances': [{'feature': f, 'importance': round(v, 6)} for f, v in imp]},
          open(os.path.join(OUT, 'feature_importances.json'), 'w'), indent=2)
json.dump({'m2_val_rmse': round(m2_val_rmse, 4), 'm2_test_rmse': round(m2_test_rmse, 4),
           'm2_val_mae': round(float(mean_absolute_error(yv2, pv2)), 4),
           'm2_test_mae': round(float(mean_absolute_error(yt_test, pt2)), 4)},
          open(os.path.join(OUT, 'metrics.json'), 'w'), indent=2)

print(f'\nWrote artifacts to {OUT}:')
for f in sorted(os.listdir(OUT)):
    print('   ', f, f'({os.path.getsize(os.path.join(OUT, f))} bytes)')
print('\nsklearn version (pin this in requirements.txt for pickle compatibility):', sklearn.__version__)
