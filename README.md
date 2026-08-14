# TurboRUL

Remaining-useful-life (RUL) prediction for turbofan engines on NASA's C-MAPSS FD001 dataset, served as a maintenance decision-support dashboard. The pipeline predicts how many flight cycles an engine has left from its sensor history, attaches a calibrated uncertainty interval to every prediction, and turns the estimate into an explicit at-risk maintenance flag with a known precision/recall trade-off.

## Results

| Metric | Validation (held-out engines) | Test (official protocol) |
|---|---|---|
| RMSE (cycles) | 12.09 | 14.09 |
| MAE (cycles) | 8.30 | 9.99 |

- **90% conformal interval:** ±20.3 cycles (split-conformal, calibrated on validation residuals). Empirical coverage: 90.0% on validation, 84% on the official test set.
- **At-risk operating point (τ = 35):** flag an engine when predicted RUL ≤ 35. On validation this catches 93.7% of truly at-risk cycles (recall) at 89.4% precision. The τ = 30/35/40 sweep ships in `artifacts/operating_point.json` so the threshold is a visible design choice, not a buried constant.

Validation numbers are row-level over all cycles of the 20% of training engines held out by an engine-level split; test numbers follow the official FD001 protocol (one prediction per engine at its final observed cycle, 100 engines).

## Method

- **Model (M2):** RandomForest (200 trees, depth 12, fixed seed) on 60 trajectory features: for each of 15 informative sensors, the current value, 5-cycle rolling mean and standard deviation, and drift from the engine's own first-cycle baseline.
- **Leakage discipline, the part that matters:**
  - The train/validation split is by **engine**, not by row — no engine contributes cycles to both sides.
  - All trajectory features are **causal**: rolling statistics and drift at cycle *t* use only cycles ≤ *t*.
  - Zero-variance sensor screening and feature scaling are fit on the **training split only**.
  - RUL labels are capped at 125 cycles (standard for FD001), so the model is not rewarded for guessing the length of long healthy plateaus.
- **Uncertainty:** split-conformal quantile of absolute validation residuals — distribution-free, no retraining.

## Dashboard

```bash
pip install -r requirements.txt
streamlit run app.py
```

Pick a test engine (or upload a C-MAPSS-schema history), scrub through its cycles, and the app shows the predicted RUL with its 90% interval, the at-risk flag at your chosen τ, a three-tier action recommendation, the sensor trends that drive the model globally, and which sensors have drifted furthest from this engine's own healthy baseline.

The app serves the frozen model in `artifacts/` and introduces no new statistics; if the pickled model cannot load on your scikit-learn version, it retrains M2 from the bundled training data with the identical `turborul_core` code (a few seconds) and says so in the sidebar.

## Reproduce

```bash
python export_artifacts.py   # rebuilds ./artifacts from CMAPSSData/ end to end
```

`turborul_core.py` is the single locked definition of the pipeline; the export script and the app both import it, so the served model cannot drift from the reported one.

## Limitations

- FD001 only: one operating condition, one fault mode. The harder C-MAPSS subsets (FD002–FD004) are out of scope here.
- Conformal coverage degrades from 90.0% (validation) to 84% on the test set — the interval is calibrated on full held-out trajectories, and the official test protocol scores engines truncated mid-life, a mild distribution shift the interval does not fully absorb.
- The RUL cap (125) means early-life predictions saturate by design; the model ranks risk near end-of-life rather than estimating true remaining life for healthy engines.
- A RandomForest on windowed features is a deliberately simple, inspectable baseline — no sequence model is claimed or needed for these numbers.

## Data

NASA C-MAPSS turbofan degradation data (FD001), included under `CMAPSSData/`. Sensor channel meanings follow Saxena & Goebel, *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*, PHM 2008.
