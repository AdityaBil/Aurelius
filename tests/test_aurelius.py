"""Unit, parity, integrity, and API contract tests for Aurelius."""

from __future__ import annotations

import json
import os
import shutil
import sys
import types
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from aurelius_core.bundle import load_and_verify_bundle
from aurelius_core.calibration import apply_decision_policy, fuse_technical_and_sentiment
from aurelius_core.features import MODEL_FEATURES, compute_features, extract_model_rows
from aurelius_core.market_data import (
    MarketHistory,
    _scale_gbp_pence,
    clear_market_caches,
    fetch_price_history,
    validate_symbol,
)
from aurelius_core.sentiment import _clean_company_name, _is_relevant_headline, clear_sentiment_cache
from aurelius_core.universe import get_training_symbols, infer_market_context, load_universe, resolve_bare_candidates

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_synthetic_ohlcv(n: int = 240, scale: float = 1.0, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n)
    rets = rng.normal(0.0004, 0.015, size=n)
    close = 100.0 * scale * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0.0, 0.004, size=n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.005, 0.004, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.005, 0.004, size=n)))
    vol = rng.integers(1_000_000, 15_000_000, size=n).astype(float)
    return pd.DataFrame(
        {"Date": dates, "Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}
    )


def test_feature_parity_and_scale_invariance():
    df = _make_synthetic_ohlcv(240, scale=1.0, seed=11)
    df_10x = df.copy()
    for col in ("Open", "High", "Low", "Close"):
        df_10x[col] = df_10x[col] * 10.0

    spy = _make_synthetic_ohlcv(240, scale=4.5, seed=22)
    vix = _make_synthetic_ohlcv(240, scale=0.2, seed=33)

    f1 = extract_model_rows(compute_features(df, spy_df=spy, vix_df=vix))
    f2 = extract_model_rows(compute_features(df, spy_df=spy, vix_df=vix))
    f_10x = extract_model_rows(compute_features(df_10x, spy_df=spy, vix_df=vix))

    # Bit-for-bit identical between repeated calls
    assert np.array_equal(f1[MODEL_FEATURES].to_numpy(), f2[MODEL_FEATURES].to_numpy())
    assert np.isfinite(f1[MODEL_FEATURES].to_numpy()).all()
    assert len(MODEL_FEATURES) == 62

    # Scale-invariance: 10x price multiplier leaves stationary feature matrix identical
    assert np.allclose(
        f1[MODEL_FEATURES].to_numpy(),
        f_10x[MODEL_FEATURES].to_numpy(),
        atol=1e-6,
    )

    # Sequence-length invariance (150-day slice vs 240-day slice match on final 30 rows)
    f_short = extract_model_rows(compute_features(df.iloc[-150:].reset_index(drop=True), spy_df=spy, vix_df=vix))
    # Wilder RSI EWM converges tightly within ~70 bars; stationary rolling features match exactly
    rolling_exact_cols = [
        "log_ret_1", "log_ret_5", "log_ret_20", "close_ma20_ratio", "bb_width",
        "obv_slope_10", "vpt_flow_20", "parkinson_vol_20", "rel_ret_20",
    ]
    assert np.allclose(
        f1[rolling_exact_cols].tail(20).to_numpy(),
        f_short[rolling_exact_cols].tail(20).to_numpy(),
        atol=1e-6,
    )


def test_bundle_integrity_and_fail_closed(tmp_path):
    bundle = load_and_verify_bundle(BASE_DIR)
    assert bundle is not None and bundle.verified is True
    assert bundle.features == MODEL_FEATURES

    # Copy bundle to temp dir and tamper with threshold -> must fail closed
    for fname in ["model_config.json", "scaler.pkl"] + list(bundle.config.get("artifacts", [])):
        shutil.copy2(os.path.join(BASE_DIR, fname), tmp_path / fname)
    assert load_and_verify_bundle(str(tmp_path)) is not None

    cfg_path = tmp_path / "model_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["decision_thresholds"]["upper_threshold"] = 0.1234
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    assert load_and_verify_bundle(str(tmp_path)) is None


def test_symbol_validation_and_decision_policy():
    assert validate_symbol("aapl")[0] == "AAPL"
    assert validate_symbol("brk-b")[0] == "BRK-B"
    assert validate_symbol("btc-usd")[0] == "BTC-USD"
    assert validate_symbol("reliance.ns")[0] == "RELIANCE.NS"
    assert validate_symbol("")[0] is None
    assert validate_symbol("TOOLONGSYMBOLNAME123")[0] is None
    assert validate_symbol("AAPL;DROP")[0] is None

    # Neutral dead-zone check
    neu = apply_decision_policy(0.52, lower_threshold=0.495, upper_threshold=0.56)
    assert neu["signal"] == "NEUTRAL"
    assert neu["conviction_tier"] == "LOW"

    # Conflicting sentiment shifts probability conservatively and widens neutral band
    fus = fuse_technical_and_sentiment(0.54, -0.8)
    assert fus["signal_conflict"] is True
    assert fus["final_probability_up"] < 0.54
    conflict_dec = apply_decision_policy(
        fus["final_probability_up"],
        lower_threshold=0.495,
        upper_threshold=0.56,
        signal_conflict=fus["signal_conflict"],
    )
    assert conflict_dec["signal"] == "NEUTRAL"


def test_flask_endpoints_and_failure_fallback():
    import app as backend

    client = backend.app.test_client()
    h = client.get("/health")
    assert h.status_code == 200
    hj = h.get_json()
    assert hj["status"] == "ok"
    assert hj["bundle_verified"] is True
    assert hj["runtime_features"] == len(MODEL_FEATURES)

    mi = client.get("/model_info")
    assert mi.status_code == 200
    mij = mi.get_json()
    assert mij["bundle_verified"] is True
    assert "holdout" in mij["validation_metrics"]

    # Invalid symbol -> 400
    bad = client.post("/api/predict", json={"symbol": "BAD SYMBOL!"})
    assert bad.status_code == 400

    # Simulated Yahoo benchmark & news outage fallback -> 200 OK with clean neutral sentiment
    clear_market_caches()
    clear_sentiment_cache()
    synth_hist = MarketHistory(
        symbol="BRK-B",
        df=_make_synthetic_ohlcv(200, scale=4.0, seed=99),
        meta={"short_name": "Berkshire Hathaway Inc.", "currency": "USD", "exchange_name": "NYQ", "exchange_timezone": "America/New_York"},
        source="mock",
    )
    with patch("app.fetch_price_history", return_value=synth_hist), \
         patch("app.fetch_market_benchmarks", return_value=(None, None)), \
         patch("app.fetch_news_items", return_value=[]):
        resp = client.post("/api/predict", json={"symbol": "BRK-B"})

    assert resp.status_code == 200
    data = resp.get_json()
    required_keys = {
        "symbol", "signal", "probability_up", "probability_down", "probability",
        "confidence", "latest_price", "current_price", "rsi", "macd", "bb_width",
        "volume_ratio", "sentiment_score", "headlines", "recent_data", "timestamp", "model_used",
    }
    assert required_keys.issubset(data.keys())
    assert data["symbol"] == "BRK-B"
    assert data["confidence_status"] == "calibrated"
    assert data["sentiment_score"] == 0.0
    assert data["sentiment_status"] == "no_relevant_headlines"
    assert data["market_regime"]["benchmark_available"] is False
    assert abs((data["probability_up"] + data["probability_down"]) - 1.0) < 1e-3
    assert data["signal"] in {"UP", "NEUTRAL", "DOWN"}


def test_gradio_predict_ui_contract():
    # Provide lightweight Gradio stub if gradio package is absent in local Python test env
    if "gradio" not in sys.modules:
        gr_stub = types.ModuleType("gradio")

        class _Ctx:
            def __init__(self, *a, **kw): pass
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def click(self, *a, **kw): pass
            def submit(self, *a, **kw): pass
            def queue(self): return self
            def launch(self, *a, **kw): pass

        gr_stub.Blocks = _Ctx
        gr_stub.Row = _Ctx
        gr_stub.Markdown = _Ctx
        gr_stub.Textbox = _Ctx
        gr_stub.Button = _Ctx
        gr_stub.JSON = _Ctx
        gr_stub.Dataframe = _Ctx
        gr_stub.themes = types.SimpleNamespace(Soft=lambda: None)
        sys.modules["gradio"] = gr_stub

    import gradio_app

    # Empty symbol guard
    d0, s0, df0, h0 = gradio_app.predict_ui("")
    assert "error" in d0
    assert df0.empty

    synth_hist = MarketHistory(
        symbol="RELIANCE.NS",
        df=_make_synthetic_ohlcv(200, scale=13.0, seed=55),
        meta={"short_name": "RELIANCE INDUSTRIES LTD", "currency": "INR", "exchange_name": "NSI", "exchange_timezone": "Asia/Kolkata"},
        source="mock",
    )
    with patch("app.fetch_price_history", return_value=synth_hist), \
         patch("app.fetch_market_benchmarks", return_value=(_make_synthetic_ohlcv(200, scale=5.0, seed=1), _make_synthetic_ohlcv(200, scale=0.2, seed=2))), \
         patch("app.fetch_news_items", return_value=[]):
        details, status_md, recent_df, headline_md = gradio_app.predict_ui("RELIANCE.NS")

    assert details["symbol"] == "RELIANCE.NS"
    assert details["confidence_status"] == "calibrated"
    assert "confidence" in details and "signal" in details
    assert isinstance(recent_df, pd.DataFrame) and len(recent_df) == 60
    assert details["signal"] in status_md


def test_universe_manifest_and_regional_benchmarks():
    manifest = load_universe()
    assert len(manifest.assets) == 140
    assert len({a.ticker for a in manifest.assets}) == 140
    assert len(manifest.summary_by_market()) == 10

    train_syms = get_training_symbols()
    assert len(train_syms) == 139
    assert "BTC-USD" not in train_syms
    assert "M&M.NS" in train_syms
    assert "BRK-B" in train_syms
    assert "RO.SW" in train_syms

    # Exact manifest routing
    assert infer_market_context("RELIANCE.NS")["benchmark"] == "^NSEI"
    assert infer_market_context("RELIANCE.NS")["shift_vix_days"] == 1
    assert infer_market_context("RELIANCE.NS")["shift_bench_days"] == 0

    assert infer_market_context("D05.SI")["benchmark"] == "EFA"
    assert infer_market_context("D05.SI")["shift_bench_days"] == 1
    assert infer_market_context("D05.SI")["shift_vix_days"] == 1

    assert infer_market_context("7203.T")["benchmark"] == "^N225"
    assert infer_market_context("ASML.AS")["benchmark"] == "^STOXX50E"
    assert infer_market_context("AZN.L")["benchmark"] == "^FTSE"
    assert infer_market_context("RY.TO")["benchmark"] == "^GSPTSE"
    assert infer_market_context("RY.TO")["shift_vix_days"] == 0
    assert infer_market_context("CBA.AX")["benchmark"] == "^AXJO"
    assert infer_market_context("AAPL")["benchmark"] == "SPY"
    assert infer_market_context("AAPL")["shift_vix_days"] == 0

    # Suffix fallback for custom symbols not listed in universe.json
    assert infer_market_context("ZOMATO.NS")["benchmark"] == "^NSEI"
    assert infer_market_context("BMW.DE")["benchmark"] == "^STOXX50E"
    assert infer_market_context("SONY.T")["benchmark"] == "^N225"
    assert infer_market_context("LLOY.L")["benchmark"] == "^FTSE"
    assert infer_market_context("ETH-USD")["benchmark"] == "SPY"


def test_causal_timezone_shift_prevents_same_day_us_close_leakage():
    asset_df = _make_synthetic_ohlcv(120, scale=1.0, seed=7)
    bench_df = _make_synthetic_ohlcv(120, scale=2.0, seed=8)
    vix_df = _make_synthetic_ohlcv(120, scale=0.18, seed=9)
    vix_df["Close"] = 18.0
    # Inject a massive US-close VIX spike ONLY on the final trading date
    vix_df.loc[vix_df.index[-1], "Close"] = 65.0

    no_shift = extract_model_rows(
        compute_features(asset_df, spy_df=bench_df, vix_df=vix_df, shift_vix_days=0)
    )
    shifted = extract_model_rows(
        compute_features(asset_df, spy_df=bench_df, vix_df=vix_df, shift_vix_days=1)
    )
    assert np.isclose(no_shift["vix_level"].iloc[-1], 0.65, atol=1e-6)
    assert np.isclose(shifted["vix_level"].iloc[-1], 0.18, atol=1e-6)


def test_symbol_validation_gbp_scaling_and_sentiment_matching():
    assert validate_symbol("m&m.ns")[0] == "M&M.NS"
    assert validate_symbol("7203.t")[0] == "7203.T"
    assert validate_symbol("1299.hk")[0] == "1299.HK"

    df = _make_synthetic_ohlcv(10, scale=100.0, seed=1)
    scaled_df, norm_cur, reg_px = _scale_gbp_pence(df, "GBp", 14526.0)
    assert norm_cur == "GBP"
    assert np.isclose(reg_px, 145.26, atol=1e-6)
    assert np.allclose(scaled_df["Close"].to_numpy(), df["Close"].to_numpy() * 0.01)

    assert _is_relevant_headline("Toyota Motor lifts full-year profit outlook", "7203.T", _clean_company_name("7203.T"))
    assert _is_relevant_headline("AIA Group posts strong new business growth in Hong Kong", "1299.HK", _clean_company_name("1299.HK"))
    assert _is_relevant_headline("DBS Group net income beats estimates", "D05.SI", _clean_company_name("D05.SI"))
    assert _is_relevant_headline("BP raises quarterly dividend after cash flow beat", "BP.L", _clean_company_name("BP.L"))
    assert _is_relevant_headline("Mahindra & Mahindra SUV sales surge 18%", "M&M.NS", _clean_company_name("M&M.NS"))


def test_api_universe_and_regional_predict_routing():
    import app as backend

    client = backend.app.test_client()
    uresp = client.get("/api/universe")
    assert uresp.status_code == 200
    uj = uresp.get_json()
    assert uj["total"] == 140
    assert "India" in uj["markets"] and uj["markets"]["India"] == 50
    assert len(uj["assets"]) == 140

    clear_market_caches()
    clear_sentiment_cache()
    synth_jp = MarketHistory(
        symbol="7203.T",
        df=_make_synthetic_ohlcv(200, scale=30.0, seed=42),
        meta={"short_name": "TOYOTA MOTOR CORP", "currency": "JPY", "exchange_name": "JPX", "exchange_timezone": "Asia/Tokyo"},
        source="mock",
    )
    bench_nikkei = _make_synthetic_ohlcv(200, scale=350.0, seed=43)
    bench_vix = _make_synthetic_ohlcv(200, scale=0.2, seed=44)
    with patch("app.fetch_price_history", return_value=synth_jp), \
         patch("app.fetch_market_benchmarks", return_value=(bench_nikkei, bench_vix)) as bm_mock, \
         patch("app.fetch_news_items", return_value=[]):
        resp = client.post("/api/predict", json={"symbol": "7203.T"})

    assert resp.status_code == 200
    data = resp.get_json()
    assert data["symbol"] == "7203.T"
    assert data["market_regime"]["benchmark_symbol"] == "^N225"
    assert data["market_regime"]["market"] == "Japan"
    assert bm_mock.call_args.kwargs["benchmark_symbol"] == "^N225"


def test_bare_local_symbol_resolution():
    cands_sbin = resolve_bare_candidates("SBIN")
    assert cands_sbin[0] == "SBIN.NS"
    assert "SBIN.BO" in cands_sbin

    cands_toyota = resolve_bare_candidates("7203")
    assert cands_toyota[0] == "7203.T"

    cands_wipro = resolve_bare_candidates("WIPRO")
    assert cands_wipro[:2] == ["WIPRO.NS", "WIPRO.BO"]

    # Qualified symbols do not trigger bare expansion
    assert resolve_bare_candidates("SBIN.NS") == []
    assert resolve_bare_candidates("BTC-USD") == []

    clear_market_caches()
    nse_hist = MarketHistory(
        symbol="SBIN.NS",
        df=_make_synthetic_ohlcv(120, scale=8.0, seed=12),
        meta={"short_name": "State Bank of India", "currency": "INR", "exchange_name": "NSI", "exchange_timezone": "Asia/Kolkata"},
        source="mock",
    )

    def _mock_fetch(sym, **kwargs):
        if sym == "SBIN.NS":
            return nse_hist
        return None

    with patch("aurelius_core.market_data._fetch_single_symbol_history", side_effect=_mock_fetch):
        resolved = fetch_price_history("SBIN", period="1y", min_rows=80)
    assert resolved is not None
    assert resolved.symbol == "SBIN.NS"
    assert resolved.meta["requested_symbol"] == "SBIN"
    assert resolved.meta["symbol_used"] == "SBIN.NS"
