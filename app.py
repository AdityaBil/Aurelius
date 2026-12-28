"""Aurelius Flask backend serving verified calibrated predictions and diagnostics."""

from __future__ import annotations

import mimetypes
import os
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

mimetypes.add_type("image/webp", ".webp")

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from aurelius_core.bundle import LoadedBundle, load_and_verify_bundle
from aurelius_core.calibration import apply_decision_policy, fuse_technical_and_sentiment
from aurelius_core.features import (
    FEATURE_SCHEMA_VERSION,
    MODEL_FEATURES,
    compute_features,
    extract_model_rows,
)
from aurelius_core.market_data import (
    fetch_market_benchmarks,
    fetch_price_history,
    fetch_watchlist_quotes,
    validate_symbol,
)
from aurelius_core.sentiment import (
    fetch_news_items,
    is_finbert_ready,
    load_finbert,
    load_finbert_async,
    score_news_sentiment,
)
from aurelius_core.universe import infer_market_context, load_universe

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, static_folder=BASE_DIR, static_url_path="")
CORS(app)

bundle: LoadedBundle | None = None
model_config: dict = {}
runtime_features: list[str] = list(MODEL_FEATURES)
runtime_lookback: int = 20
runtime_threshold: float = 0.5
runtime_model_name: str | None = None
finbert_ok: bool = False


def load_artifacts(*, load_nlp: bool = True) -> None:
    """Load and cryptographically verify atomic model bundle and FinBERT."""
    global bundle, model_config, runtime_features, runtime_lookback
    global runtime_threshold, runtime_model_name, finbert_ok

    bundle = load_and_verify_bundle(BASE_DIR)
    if bundle is not None and bundle.verified:
        model_config = dict(bundle.config)
        runtime_features = list(bundle.features)
        runtime_lookback = bundle.lookback
        runtime_threshold = float(bundle.thresholds.get("upper_threshold", 0.55))
        runtime_model_name = bundle.config.get("active_model_type", "Calibrated Ensemble")
    else:
        bundle = None
        model_config = {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "lookback": 20,
            "forward_days": 3,
            "features": list(MODEL_FEATURES),
            "decision_thresholds": {"lower_threshold": 0.47, "upper_threshold": 0.53},
        }
        runtime_features = list(MODEL_FEATURES)
        runtime_lookback = 20
        runtime_threshold = 0.53
        runtime_model_name = "heuristic_fallback"

    if load_nlp:
        # Warm FinBERT in background so server startup & health checks return immediately
        load_finbert_async(BASE_DIR)


load_artifacts(load_nlp=True)


def _heuristic_fallback_probability(last_row: pd.Series) -> float:
    """Conservative bounded fallback used ONLY if verified bundle artifacts are absent."""
    rsi = float(last_row.get("RSI_14", 50.0))
    macd_pct = float(last_row.get("macd_pct", 0.0))
    rel_5 = float(last_row.get("rel_ret_5", 0.0))
    score = 0.50 + (rsi - 50.0) / 400.0 + macd_pct * 0.8 + rel_5 * 0.4
    return float(np.clip(score, 0.35, 0.65))


@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/health")
def health():
    verified = bool(bundle is not None and bundle.verified)
    manifest = load_universe()
    return jsonify(
        {
            "status": "ok",
            "model": verified,
            "scaler": verified,
            "bundle_verified": verified,
            "finbert": is_finbert_ready(),
            "schema_version": FEATURE_SCHEMA_VERSION,
            "runtime_model": runtime_model_name,
            "runtime_lookback": runtime_lookback,
            "runtime_features": len(runtime_features),
            "universe_count": len(manifest.assets),
            "bundle_sha256": model_config.get("bundle_sha256"),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )


@app.route("/model_info")
def model_info():
    verified = bool(bundle is not None and bundle.verified)
    manifest = load_universe()
    return jsonify(
        {
            "config": model_config,
            "model_loaded": verified,
            "scaler_loaded": verified,
            "bundle_verified": verified,
            "finbert_loaded": is_finbert_ready(),
            "runtime_model": runtime_model_name,
            "runtime_lookback": runtime_lookback,
            "runtime_features": runtime_features,
            "universe_count": len(manifest.assets),
            "hyperparameters": model_config.get("hyperparameters", {}),
            "validation_metrics": model_config.get("validation_metrics", {}),
            "feature_importances": model_config.get("feature_importances", []),
            "decision_thresholds": model_config.get("decision_thresholds", {}),
        }
    )


@app.route("/api/universe")
def api_universe():
    manifest = load_universe()
    return jsonify(
        {
            "snapshot_date": manifest.snapshot_date,
            "total": len(manifest.assets),
            "markets": manifest.summary_by_market(),
            "benchmarks": manifest.benchmarks,
            "assets": [a.to_public_dict() for a in manifest.assets],
        }
    )


@app.route("/api/market_tape")
def market_tape():
    try:
        raw_syms = request.args.get("symbols")
        market_filter = request.args.get("market")
        symbols: list[str] | None = None
        if raw_syms:
            symbols = [s.strip().upper() for s in raw_syms.split(",") if s.strip()][:24]
        elif market_filter:
            manifest = load_universe()
            symbols = [
                a.ticker
                for a in manifest.assets
                if a.market.lower() == market_filter.strip().lower()
            ][:16]
        quotes = fetch_watchlist_quotes(symbols=symbols)
        return jsonify({"quotes": quotes, "timestamp": datetime.now(timezone.utc).isoformat()})
    except Exception as exc:
        return jsonify({"quotes": [], "error": str(exc)}), 200


@app.route("/predict", methods=["POST"])
@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        body = request.get_json(force=True, silent=True) or {}
        symbol, err = validate_symbol(body.get("symbol"))
        if err or not symbol:
            return jsonify({"error": err or "invalid symbol"}), 400

        # Run price history, regional benchmarks (+ ^VIX), and news fetch concurrently
        mkt_ctx = infer_market_context(symbol)
        pool = ThreadPoolExecutor(max_workers=3)
        try:
            hist_fut = pool.submit(fetch_price_history, symbol, period="1y", min_rows=80)
            bm_fut = pool.submit(
                fetch_market_benchmarks,
                benchmark_symbol=mkt_ctx["benchmark"],
                fallback_benchmark=mkt_ctx["fallback_benchmark"],
                period="1y",
            )
            news_fut = pool.submit(fetch_news_items, symbol)

            hist = hist_fut.result()
            if hist is None or len(hist.df) < 80:
                pool.shutdown(wait=False, cancel_futures=True)
                return jsonify(
                    {
                        "error": (
                            f"Not enough historical trading data for {symbol} "
                            "(need at least 80 daily bars). Verify the ticker symbol."
                        )
                    }
                ), 400

            df = hist.df
            resolved_symbol = hist.symbol or symbol
            resolved_ctx = infer_market_context(resolved_symbol)
            if (
                resolved_ctx["benchmark"] != mkt_ctx["benchmark"]
                or resolved_ctx["fallback_benchmark"] != mkt_ctx["fallback_benchmark"]
            ):
                spy_df, vix_df = fetch_market_benchmarks(
                    benchmark_symbol=resolved_ctx["benchmark"],
                    fallback_benchmark=resolved_ctx["fallback_benchmark"],
                    period="1y",
                )
            else:
                spy_df, vix_df = bm_fut.result()
            mkt_ctx = resolved_ctx

            if resolved_symbol != symbol:
                news_items = fetch_news_items(resolved_symbol, short_name=hist.meta.get("short_name"))
            else:
                news_items = news_fut.result()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        df_feat = compute_features(
            df,
            spy_df=spy_df,
            vix_df=vix_df,
            shift_bench_days=int(mkt_ctx["shift_bench_days"]),
            shift_vix_days=int(mkt_ctx["shift_vix_days"]),
        )
        clean_feat = extract_model_rows(df_feat)
        if len(clean_feat) < runtime_lookback:
            return jsonify(
                {
                    "error": (
                        f"Insufficient post-warmup trading rows for {resolved_symbol} "
                        f"({len(clean_feat)} < {runtime_lookback})."
                    )
                }
            ), 400

        # Score FinBERT sentiment (gracefully degrades to 0.0 on failure)
        sentiment_res = score_news_sentiment(news_items, base_dir=BASE_DIR)

        last_row = clean_feat.iloc[-1]
        feat_matrix = clean_feat[runtime_features].to_numpy(dtype=np.float32)

        if bundle is not None and bundle.verified:
            tech_out = bundle.predict_technical_probability(feat_matrix)
            p_tech = tech_out["calibrated_probability_up"]
            raw_score = tech_out["raw_model_score"]
            comp_probs = tech_out["component_probabilities"]
            fusion = fuse_technical_and_sentiment(
                p_tech,
                sentiment_res["effective_sentiment"],
                max_log_odds_shift=float(
                    model_config.get("sentiment_fusion", {}).get("max_log_odds_shift", 0.25)
                ),
            )
            prob_up = fusion["final_probability_up"]
            thresholds = bundle.thresholds
            confidence_status = "calibrated"
            model_used = "calibrated_ensemble"
            drivers = bundle.explain_prediction(feat_matrix, top_k=6)
        else:
            p_tech = _heuristic_fallback_probability(last_row)
            raw_score = round(p_tech * 100.0, 2)
            comp_probs = {"heuristic": round(p_tech, 4)}
            fusion = fuse_technical_and_sentiment(p_tech, sentiment_res["effective_sentiment"])
            prob_up = fusion["final_probability_up"]
            thresholds = {"lower_threshold": 0.47, "upper_threshold": 0.53}
            confidence_status = "uncalibrated"
            model_used = "heuristic_fallback"
            drivers = []

        decision = apply_decision_policy(
            prob_up,
            lower_threshold=float(thresholds.get("lower_threshold", 0.495)),
            upper_threshold=float(thresholds.get("upper_threshold", 0.56)),
            signal_conflict=fusion["signal_conflict"],
            vol_ratio_5_20=float(last_row.get("vol_ratio_5_20", 1.0)),
            vix_level=float(last_row.get("vix_level", 0.20)),
        )

        signal = decision["signal"]
        confidence = decision["confidence"]
        prob_down = round(1.0 - prob_up, 4)

        latest_price = round(float(df["Close"].iloc[-1]), 2)
        prev_close = float(df["Close"].iloc[-2]) if len(df) >= 2 else float(df["Close"].iloc[-1])
        day_change_pct = round(((float(df["Close"].iloc[-1]) / prev_close) - 1.0) * 100.0, 2) if prev_close > 0 else 0.0

        rsi_val = float(last_row.get("RSI_14", np.nan))
        macd_val = float(last_row.get("MACD", np.nan))
        bb_width = float(last_row.get("BB_width", np.nan))
        vol_ratio = float(last_row.get("Volume_Ratio", np.nan))
        vol_20 = float(last_row.get("vol_20", np.nan))

        tail_df = df.tail(60)
        recent_rows = [
            {
                "Date": dt.strftime("%Y-%m-%d"),
                "Open": round(float(o), 4),
                "High": round(float(h), 4),
                "Low": round(float(l), 4),
                "Close": round(float(c), 4),
                "Volume": int(v),
            }
            for dt, o, h, l, c, v in zip(
                tail_df["Date"],
                tail_df["Open"],
                tail_df["High"],
                tail_df["Low"],
                tail_df["Close"],
                tail_df["Volume"],
            )
        ]

        holdout_metrics = (model_config.get("validation_metrics") or {}).get("holdout", {})
        regime_info = {
            "benchmark_available": bool(last_row.get("benchmark_available", False)),
            "benchmark_symbol": mkt_ctx["benchmark"],
            "market": hist.meta.get("market") or mkt_ctx["market"],
            "vix_level": round(float(last_row.get("vix_level", 0.20)) * 100.0, 2),
            "vol_20_ann_pct": round(vol_20 * np.sqrt(252.0) * 100.0, 2) if np.isfinite(vol_20) else None,
            "vol_ratio_5_20": round(float(last_row.get("vol_ratio_5_20", 1.0)), 2),
            "rel_ret_20_pct": round(float(last_row.get("rel_ret_20", 0.0)) * 100.0, 2),
            "spy_above_ma50": bool(float(last_row.get("spy_above_ma50", 0.5)) >= 0.5),
            "beta_60": round(float(last_row.get("beta_60", 1.0)), 2),
            "atr_pct": round(float(last_row.get("atr_ratio", 0.0)) * 100.0, 2),
        }

        return jsonify(
            {
                # Strictly preserved backward-compatible keys
                "symbol": resolved_symbol,
                "signal": signal,
                "prediction": signal,
                "probability_up": round(prob_up, 4),
                "probability_down": prob_down,
                "probability": round(confidence, 2),
                "confidence": round(confidence, 2),
                "latest_price": latest_price,
                "current_price": latest_price,
                "rsi": round(rsi_val, 2) if np.isfinite(rsi_val) else None,
                "macd": round(macd_val, 4) if np.isfinite(macd_val) else None,
                "bb_width": round(bb_width, 4) if np.isfinite(bb_width) else None,
                "volume_ratio": round(vol_ratio, 4) if np.isfinite(vol_ratio) else None,
                "sentiment_score": sentiment_res["sentiment_score"],
                "headlines": sentiment_res["headlines"][:15],
                "recent_data": recent_rows,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model_used": model_used,
                # Additive calibrated probability, sentiment, and diagnostics fields
                "confidence_status": confidence_status,
                "raw_model_score": raw_score,
                "model_score": raw_score,
                "conviction_tier": decision["conviction_tier"],
                "decision_thresholds": {
                    "lower": decision["effective_lower_threshold"],
                    "upper": decision["effective_upper_threshold"],
                },
                "technical_probability_up": fusion["technical_probability_up"],
                "sentiment_probability_delta": fusion["sentiment_probability_delta"],
                "signal_conflict": fusion["signal_conflict"],
                "uncertainty_reasons": decision["uncertainty_reasons"],
                "articles_analysed": sentiment_res["articles_analysed"],
                "sentiment_status": sentiment_res["sentiment_status"],
                "headline_details": sentiment_res["headline_details"],
                "feature_drivers": drivers,
                "component_probabilities": comp_probs,
                "market_regime": regime_info,
                "day_change_pct": day_change_pct,
                "asset_meta": hist.meta,
                "model_diagnostics": {
                    "bundle_version": model_config.get("bundle_version"),
                    "active_model_type": runtime_model_name,
                    "bundle_verified": confidence_status == "calibrated",
                    "lookback": runtime_lookback,
                    "num_features": len(runtime_features),
                    "forward_days": model_config.get("forward_days", 3),
                    "calibrator": (model_config.get("calibrator") or {}).get("method"),
                    "holdout_roc_auc": holdout_metrics.get("roc_auc"),
                    "holdout_brier_score": holdout_metrics.get("brier_score"),
                    "holdout_ece": holdout_metrics.get("ece"),
                    "holdout_directional_accuracy": holdout_metrics.get("directional_accuracy"),
                    "holdout_window": model_config.get("holdout_window"),
                    "hyperparameters": model_config.get("hyperparameters", {}),
                    "global_feature_importances": model_config.get("feature_importances", [])[:6],
                },
            }
        )
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)
