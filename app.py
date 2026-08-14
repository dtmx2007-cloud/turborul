"""
TurboRUL — maintenance decision-support dashboard for turbofan Remaining Useful Life (C-MAPSS FD001).

Every quantity shown here is produced by the locked modelling pipeline (turborul_core.py +
export_artifacts.py): the
trajectory-feature RandomForest (M2), its split-conformal interval, the at-risk operating point, and
the global feature importances — all loaded from ./artifacts. The app introduces NO new model or
statistic; it recomputes M2's causal trajectory features identically via turborul_core, so its
predictions match the exported model exactly.

Run locally:  streamlit run app.py
"""
import os
import json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import turborul_core as core

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, 'artifacts')
DATA_DIR = core.default_data_dir()

st.set_page_config(page_title='TurboRUL', page_icon='🛩️', layout='wide')


# ----------------------------------------------------------------------------- loaders (cached)
@st.cache_data(show_spinner=False)
def load_json(name):
    with open(os.path.join(ART, name)) as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_test():
    test = core.load(os.path.join(DATA_DIR, 'test_FD001.txt'))
    rul_path = os.path.join(DATA_DIR, 'RUL_FD001.txt')
    test_rul = pd.read_csv(rul_path, header=None, names=['RUL']).values.ravel()
    return test, test_rul


@st.cache_resource(show_spinner='Loading model…')
def load_model(useful):
    """Load the pickled M2 RF + scaler. If the pickle can't be read (e.g. a scikit-learn version
    mismatch on a fresh host), retrain from the bundled training data using the SAME core code —
    identical statistics, just rebuilt — so the app still runs and stays faithful to M2."""
    try:
        rf = joblib.load(os.path.join(ART, 'm2_rf.pkl'))
        sc = joblib.load(os.path.join(ART, 'scaler.pkl'))
        return rf, sc, 'pickled artifacts'
    except Exception as e:  # noqa: BLE001 — any unpickling/version failure falls back to retrain
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import StandardScaler
        train = core.add_rul(core.load(os.path.join(DATA_DIR, 'train_FD001.txt')))
        tr, _, _, _ = core.engine_split(train)
        d_tr, Xtr = core.traj_matrix(tr, useful)
        sc = StandardScaler().fit(Xtr.values)
        rf = RandomForestRegressor(n_estimators=200, max_depth=12, n_jobs=-1,
                                   random_state=core.RNG).fit(sc.transform(Xtr.values), d_tr['RUL'].values)
        return rf, sc, f'retrained at startup (pickle unavailable: {type(e).__name__})'


# ----------------------------------------------------------------------------- scoring helpers
def score(df_engine, rf, sc, useful):
    """Predict M2 RUL for every row of one engine's history (causal trajectory features)."""
    d, X = core.traj_matrix(df_engine, useful)
    d = d.copy()
    d['pred_RUL'] = np.clip(rf.predict(sc.transform(X.values)), 0, core.RUL_CAP)
    return d


def true_rul_curve(d_engine, last_true_rul):
    """Reconstruct the per-cycle TRUE RUL of a test engine from its single final-cycle RUL:
    true(c) = last_true_rul + (last_cycle - c), capped at RUL_CAP."""
    last_cycle = d_engine['cycle'].max()
    return np.clip(last_true_rul + (last_cycle - d_engine['cycle'].values), 0, core.RUL_CAP)


def top_sensors_by_importance(imp_list, useful, n=4):
    """Sum feature importances back to the parent sensor and return the top-n useful sensors."""
    agg = {s: 0.0 for s in useful}
    for row in imp_list:
        for s in useful:
            if row['feature'].startswith(s + '_'):
                agg[s] += row['importance']
                break
    return [s for s, _ in sorted(agg.items(), key=lambda t: -t[1])[:n]]


# ----------------------------------------------------------------------------- load everything
config = load_json('config.json')
conformal = load_json('conformal.json')
op = load_json('operating_point.json')
importances = load_json('feature_importances.json')['importances']
useful = config['useful']
feat_names = config['feature_names']
rf, sc, model_src = load_model(useful)
test_df, test_rul = load_test()

q90 = conformal['0.90']['q']
sweep_by_tau = {row['tau']: row for row in op['sweep']}

# drift scale per useful sensor (from the trained scaler's *_drift columns) for ranking
drift_scale = {}
for s in useful:
    idx = feat_names.index(f'{s}_drift')
    drift_scale[s] = sc.scale_[idx] if sc.scale_[idx] > 0 else 1.0


# ----------------------------------------------------------------------------- sidebar inputs
st.sidebar.title('🛩️ TurboRUL')
st.sidebar.caption('Turbofan remaining-useful-life decision support · FD001')

uploaded = st.sidebar.file_uploader(
    'Score your own engine (optional)',
    type=['txt', 'csv'],
    help='A C-MAPSS-schema file (26 whitespace-separated columns, no header): unit, cycle, 3 op '
         'settings, 21 sensors. Provide an engine\'s FULL cycle history — the trajectory features '
         '(rolling mean/std + drift) need the whole sequence, not a single snapshot row.')

source = 'test'
work = test_df
has_true = True
if uploaded is not None:
    try:
        up = pd.read_csv(uploaded, sep=r'\s+', header=None, names=core.COLS)
        if up.shape[1] != len(core.COLS):
            raise ValueError(f'expected {len(core.COLS)} columns, got {up.shape[1]}')
        work = up
        source = 'upload'
        has_true = False
        st.sidebar.success(f'Loaded {up["unit"].nunique()} engine(s), {len(up)} cycles.')
    except Exception as e:  # noqa: BLE001
        st.sidebar.error(f'Could not parse file: {e}')

units = sorted(work['unit'].unique().tolist())
unit = st.sidebar.selectbox('Engine (unit ID)', units, index=0)
eng = work[work['unit'] == unit].sort_values('cycle')
cyc_min, cyc_max = int(eng['cycle'].min()), int(eng['cycle'].max())
cycle = st.sidebar.slider('Cycle just completed (N)', cyc_min, cyc_max, cyc_max)

tau = st.sidebar.selectbox(
    'At-risk flag threshold τ', list(sweep_by_tau.keys()),
    index=list(sweep_by_tau.keys()).index(op['default_tau']),
    help='Flag the engine at-risk when predicted RUL ≤ τ. τ is chosen on the validation engines; '
         'the precision/recall shown are that operating point\'s historical reliability.')

st.sidebar.divider()
st.sidebar.caption(f'Model: M2 trajectory RandomForest · {model_src}')
st.sidebar.caption(f'Dropped zero-variance sensors: {", ".join(config["dropped"])}')


# ----------------------------------------------------------------------------- compute
scored = score(eng, rf, sc, useful)
row_now = scored[scored['cycle'] == cycle].iloc[0]
pred = float(row_now['pred_RUL'])
lo, hi = max(0.0, pred - q90), min(core.RUL_CAP, pred + q90)
at_risk = pred <= tau
opp = sweep_by_tau[tau]


# ----------------------------------------------------------------------------- header
st.title('TurboRUL — Maintenance Decision Support')
st.caption(f'Engine **#{unit}** · the engine has just completed **cycle {cycle}** of '
           f'{cyc_max} observed — what should we do now? '
           f'({"official FD001 test engine" if source == "test" else "uploaded engine"})')

tab_dash, tab_ref = st.tabs(['📊 Dashboard', '📖 Sensor reference'])

with tab_dash:
    # --- Region 1: three headline metric cards
    c1, c2, c3 = st.columns(3)
    c1.metric('Predicted RUL (M2)', f'{pred:.0f} cycles')
    c1.caption(f'90% conformal interval: **{lo:.0f} – {hi:.0f}** cycles (±{q90:.0f})')
    c2.metric('At-risk flag', 'AT RISK' if at_risk else 'OK',
              delta=f'τ = {tau}', delta_color='inverse' if at_risk else 'normal')
    c2.caption(f'Operating point (validation): precision {opp["precision"]:.0%} · recall {opp["recall"]:.0%}')
    c3.metric('Cycles observed', f'{cycle}')
    c3.caption(f'of {cyc_max} cycles in this engine\'s record')

    # --- Region 2: colour-coded recommendation badge (coarse 3-tier action guide)
    st.subheader('Recommended action')
    if pred > 50:
        st.success('🟢 **CONTINUE OPERATION** — predicted RUL > 50 cycles. No action needed now.')
    elif pred >= 30:
        st.warning('🟠 **MONITOR CLOSELY** — predicted RUL 30–50 cycles. Increase inspection cadence.')
    else:
        st.error('🔴 **SCHEDULE MAINTENANCE SOON** — predicted RUL < 30 cycles.')
    st.caption('The badge is the coarse three-tier action guide tied to the RUL bands. The at-risk flag '
               f'above uses the tuned threshold τ={tau}, so near RUL≈30–{tau} the flag may trip before '
               'the badge turns red — that is by design (recall is protected on the failing class).')

    st.divider()

    # --- Region 3: sensor-history panel
    st.subheader('Sensor history')
    plot_sensors = top_sensors_by_importance(importances, useful, n=4)
    # one small-multiple per sensor — each panel auto-scales its own y-axis, so sensors on very
    # different scales (e.g. T50 ≈ 1400 °R vs a bypass ratio) stay individually readable.
    ncols = 2
    nrows = -(-len(plot_sensors) // ncols)  # ceil
    fig = make_subplots(rows=nrows, cols=ncols, shared_xaxes=False,
                        subplot_titles=[core.sensor_label(s) for s in plot_sensors],
                        horizontal_spacing=0.10, vertical_spacing=0.16)
    for i, s in enumerate(plot_sensors):
        r, c = i // ncols + 1, i % ncols + 1
        fig.add_trace(go.Scatter(x=eng['cycle'], y=eng[s], mode='lines', line=dict(width=1.6),
                                 name=core.sensor_label(s),
                                 hovertemplate=f'{core.sensor_label(s)} — {core.sensor_desc(s)}'
                                               '<br>cycle %{x}, reading %{y:.2f}<extra></extra>'),
                      row=r, col=c)
        fig.add_vline(x=cycle, line_dash='dash', line_color='crimson', row=r, col=c)
        fig.update_yaxes(title_text='reading', row=r, col=c)
        if r == nrows:
            fig.update_xaxes(title_text='Cycle', row=r, col=c)
    fig.update_layout(height=240 * nrows, showlegend=False, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig)
    st.caption('Most informative sensors (by M2 importance): '
               + '; '.join(f'{core.sensor_label(s)} ({core.sensor_desc(s)})' for s in plot_sensors)
               + '. Vertical line marks the selected cycle. See the **Sensor reference** tab for all 21 channels.')

    st.divider()

    # --- Region 4: two diagnostic panels
    d1, d2 = st.columns(2)

    with d1:
        st.subheader('Prediction quality (this engine)')
        fig2 = go.Figure()
        if has_true:
            ytrue = true_rul_curve(scored, float(test_rul[int(unit) - 1]))
            lim = [0, core.RUL_CAP + 5]
            fig2.add_trace(go.Scatter(x=ytrue, y=scored['pred_RUL'], mode='markers',
                                      marker=dict(size=6), name='cycles'))
            fig2.add_trace(go.Scatter(x=lim, y=lim, mode='lines', line=dict(dash='dash', color='black'),
                                      name='y = x'))
            fig2.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                               xaxis_title='True RUL (cycles)', yaxis_title='Predicted RUL (cycles)',
                               xaxis_range=lim, yaxis_range=lim)
            st.plotly_chart(fig2)
            st.caption('Predicted vs true RUL across all cycles of this engine. True RUL is reconstructed '
                       'from the single final-cycle label as last_RUL + (last_cycle − c), capped at 125.')
        else:
            fig2.add_trace(go.Scatter(x=scored['cycle'], y=scored['pred_RUL'], mode='lines+markers',
                                      name='predicted RUL'))
            fig2.add_vline(x=cycle, line_dash='dash', line_color='crimson')
            fig2.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                               xaxis_title='Cycle', yaxis_title='Predicted RUL (cycles)')
            st.plotly_chart(fig2)
            st.caption('Predicted RUL trajectory over the uploaded cycles (no ground-truth RUL available '
                       'for an uploaded engine).')

    with d2:
        st.subheader('Why this prediction?')
        # global feature importances (top 10), labelled with the physical sensor meaning
        top = importances[:10][::-1]
        fig3 = go.Figure(go.Bar(
            x=[r['importance'] for r in top],
            y=[core.feature_label(r['feature']) for r in top],
            orientation='h',
            customdata=[r['feature'] for r in top],
            hovertemplate='%{y}<br>raw feature: %{customdata}'
                          '<br>importance %{x:.3f}<extra></extra>'))
        fig3.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10),
                           xaxis_title='Global feature importance')
        st.plotly_chart(fig3)

        # per-engine drift ranking at the selected cycle
        first = eng.iloc[0]
        rows = []
        for s in useful:
            raw_drift = float(row_now[s] - first[s])
            rows.append((s, raw_drift, abs(raw_drift) / drift_scale[s]))
        rank = sorted(rows, key=lambda t: -t[2])[:5]
        drift_tbl = pd.DataFrame(
            [{'sensor': s, 'measurement': core.sensor_desc(s),
              'drift from baseline': round(d, 3), 'standardized |drift|': round(z, 2)}
             for s, d, z in rank])
        st.markdown(f'**Sensors that have drifted furthest at cycle {cycle}:**')
        st.dataframe(drift_tbl, hide_index=True)
        st.caption('Rolling-mean and drift features dominate the model globally (left); the table gives a '
                   'data-level reason for *this* engine now — how far each sensor has moved from its own '
                   'cycle-1 healthy baseline, standardized so sensors are comparable.')

with tab_ref:
    st.subheader('Sensor reference — what all 21 C-MAPSS channels measure')
    ref = pd.DataFrame([
        {'column': s, 'symbol': core.sensor_symbol(s), 'measurement': core.sensor_desc(s),
         'used by model': '—  (dropped: zero variance)' if s in config['dropped'] else '✓'}
        for s in core.SENSOR_COLS])
    st.dataframe(ref, hide_index=True, height=560)
    st.caption('Names from Saxena & Goebel (PHM 2008), the paper cited by the dataset readme. '
               'The six flat sensors (s1, s5, s10, s16, s18, s19) are dropped on the training split '
               'only; M2 uses the other 15.')
