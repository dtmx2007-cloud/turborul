# Deploying TurboRUL to Streamlit Community Cloud

TurboRUL is a Streamlit dashboard that serves the locked M2 RUL pipeline. This guide takes it from
the local folder to a public, no-install URL.

## What the app needs at runtime
- `app.py`, `turborul_core.py`
- `artifacts/` — the frozen model + sidecars produced by `export_artifacts.py`
  (`m2_rf.pkl` ≈ 13 MB compressed, `scaler.pkl`, `config.json`, `conformal.json`,
  `operating_point.json`, `feature_importances.json`, `metrics.json`)
- `CMAPSSData/test_FD001.txt` and `CMAPSSData/RUL_FD001.txt` — read on every run
- `CMAPSSData/train_FD001.txt` (3.5 MB) — only read by the retrain-on-boot fallback, but ship it so
  that fallback works on any host
- `requirements.txt`

The app does **not** need the FD002–FD004 files (~40 MB) or the modelling notebook. Keep them out of
the deployed repo (see `.gitignore`) so the clone stays small and fast.

## 1. Run it locally first
```bash
pip install -r requirements.txt
python export_artifacts.py        # (re)builds ./artifacts — only needed if missing/stale
streamlit run app.py              # opens http://localhost:8501
```
Pick an engine, drag the cycle slider, try the τ selector, and upload a full-history C-MAPSS file.

## 2. Put it in a public GitHub repo
Streamlit Community Cloud deploys from a **public** GitHub repository.
```bash
git init
git add .gitignore app.py turborul_core.py export_artifacts.py requirements.txt DEPLOY.md \
        artifacts CMAPSSData/test_FD001.txt CMAPSSData/RUL_FD001.txt CMAPSSData/train_FD001.txt
git commit -m "TurboRUL dashboard + frozen M2 artifacts"
git branch -M main
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```
`m2_rf.pkl` (~13 MB) is well under GitHub's 100 MB per-file limit, so no Git LFS is required.

## 3. Deploy
1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. **Create app → Deploy a public app from GitHub.**
3. Repository = your repo, Branch = `main`, **Main file path = `app.py`**.
4. Deploy. First boot installs `requirements.txt` and may take a few minutes; you then get a public
   `https://<app>.streamlit.app` URL to share with reviewers.

## 4. Note on scikit-learn versions (important)
The pickle in `artifacts/` was built with scikit-learn 1.9.0. scikit-learn pickles are
version-sensitive. If Community Cloud resolves a **different** scikit-learn and the pickle fails to
load, `app.py` automatically **retrains M2 from the bundled `train_FD001.txt`** using the identical
`turborul_core` code — so the app still runs and stays faithful to the reported model (the sidebar
shows "retrained at startup" instead of "pickled artifacts"). For bit-identical reproduction of the
pickle, uncomment the exact pins in `requirements.txt`. If you want the fast-path pickle to load but
don't want to chase Python 3.14, the simplest robust option is to **omit `m2_rf.pkl` and let the app
retrain on boot** (training 200 trees on FD001 takes only a few seconds and is cached).

## Verify after deploy
- The public URL loads without a local install.
- Engine #34 (a late-life test engine) shows a low predicted RUL, the **AT RISK** flag, and the red
  "SCHEDULE MAINTENANCE SOON" badge.
- An early-cycle engine shows a high RUL and the green "CONTINUE OPERATION" badge.
