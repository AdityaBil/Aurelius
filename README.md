---
title: Aurelius Stock Predictor
emoji: 📈
colorFrom: green
colorTo: blue
sdk: gradio
app_file: gradio_app.py
python_version: 3.12
pinned: false
---

# Aurelius — Stock Price Movement Predictor

A calibrated short-term stock movement predictor (`UP` / `NEUTRAL` / `DOWN`) covering **140 global tickers** across **US, India (NIFTY 50), Europe, UK, Japan, Canada, Australia, Singapore, Hong Kong, and Crypto**, powered by scale-invariant stationary technical & regional benchmark regime features (`SPY`, `^NSEI`, `^STOXX50E`, `^FTSE`, `^N225`, `^GSPTSE`, `^AXJO`, `EFA`, `^VIX`), purged walk-forward ensemble modeling, and batched FinBERT news sentiment.

## Features

- 🌍 **Multi-market universe (`data/universe.json`)**: 140 curated tickers across 10 global markets with regional benchmark routing, `GBp`->`GBP` normalization, and causal US-close timezone alignment (`scripts/validate_universe.py`)
- 📈 **3-day forward direction forecast** with out-of-sample calibrated probabilities and a 3-state `UP` / `NEUTRAL` / `DOWN` conviction band
- 📰 **Multi-source financial news & FinBERT NLP** (Google News RSS + Yahoo Finance search, recency-weighted, bounded Bayesian log-odds fusion)
- 📊 **62 stationary, scale-invariant features** (Wilder RSI, Typical-Price CCI, Parkinson volatility, rolling volume/OBV flow, cross-asset regional benchmark relative momentum & `^VIX` regime) via shared `aurelius_core` parity
- 🔒 **Hash-verified atomic model bundle** with fail-closed integrity checks and per-prediction TreeSHAP/linear feature drivers

## Validating the Universe & Running Training

```bash
python scripts/validate_universe.py
python train.py
```

`train.py` downloads split/dividend-adjusted daily OHLCV history (2016–2026) across all training assets in `data/universe.json`, runs 4-fold purged walk-forward CV across baselines, L2-Logistic, LightGBM, XGBoost, and a causal Conv1D-Transformer, selects the strongest OOF ensemble, calibrates probabilities on a held-out purged calibration window, evaluates once on a strictly untouched chronological holdout, and exports `model_config.json`, `scaler.pkl`, and any selected tree/neural artifacts.

## Running the Gradio App (Hugging Face Spaces)

```bash
python gradio_app.py
```

The Hugging Face Space uses `gradio_app.py` (`sdk: gradio`, `python_version: 3.12`) and invokes the Flask backend internally via `backend.app.test_client()` without spawning a second HTTP server.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/` | Static web dashboard (`index.html`) |
| `GET`  | `/health` | Runtime & bundle integrity status |
| `GET`  | `/model_info` | Active model specs, holdout validation metrics & feature importances |
| `GET`  | `/api/universe` | Multi-market asset manifest (`data/universe.json`) & regional benchmarks |
| `GET`  | `/api/market_tape` | Cached global watchlist quotes (`?market=...` or `?symbols=...`) |
| `POST` | `/api/predict` (`/predict`) | Calibrated prediction + TreeSHAP drivers + FinBERT sentiment for `{"symbol": "AAPL"}` |
