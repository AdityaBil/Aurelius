"""Leak-free walk-forward training, model selection, calibration, and bundle export."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from aurelius_core.bundle import save_model_bundle
from aurelius_core.calibration import (
    apply_calibrator,
    calibration_bins_report,
    compute_binary_metrics,
    fit_platt_logit_calibrator,
    select_best_calibrator,
    select_decision_band,
)
from aurelius_core.features import DEFAULT_FORWARD_DAYS, DEFAULT_LOOKBACK, HUMAN_FEATURE_LABELS, MODEL_FEATURES
from aurelius_core.modeling import (
    RobustScalerParams,
    build_causal_sequence_transformer,
    build_ticker_dataset,
    fit_lightgbm_model,
    fit_logistic_model,
    fit_xgboost_model,
    predict_lightgbm_booster,
    predict_logistic_model,
    predict_xgboost_booster,
    purged_walk_forward_splits,
)
from aurelius_core.universe import get_training_symbols

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
SEED = 42

DEFAULT_FALLBACK_SYMBOLS: list[str] = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AMD", "AVGO", "CRM", "INTC", "QCOM",
    "JPM", "GS", "BAC", "V", "JNJ", "UNH", "LLY", "XOM", "CVX", "COST", "WMT", "PG", "CAT", "HD",
    "BRK-B", "SPY", "QQQ",
]
SYMBOLS: list[str] = get_training_symbols() or DEFAULT_FALLBACK_SYMBOLS

START_DATE = "2016-01-01"
END_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")

# Strictly chronological split dates with >= 6 trading days purged embargo around boundaries
PRE_HOLDOUT_END = "2024-09-20"
HOLDOUT_START = "2024-10-01"

LOOKBACK = DEFAULT_LOOKBACK
FORWARD_DAYS = DEFAULT_FORWARD_DAYS


def _build_scaled_window_sequence(
    blocks: list[np.ndarray],
    seq_refs: np.ndarray,
    indices: np.ndarray,
    y: np.ndarray | None,
    scaler: RobustScalerParams,
    *,
    lookback: int = LOOKBACK,
    batch_size: int = 1024,
    shuffle: bool = False,
    seed: int = SEED,
):
    from tensorflow import keras

    class _ScaledWindowSequence(keras.utils.Sequence):
        def __init__(self) -> None:
            super().__init__()
            self.base_indices = np.asarray(indices, dtype=np.int64)
            self.order = self.base_indices.copy()
            self.rng = np.random.default_rng(seed)
            if shuffle:
                self.rng.shuffle(self.order)

        def __len__(self) -> int:
            return max(1, int(math.ceil(len(self.order) / batch_size)))

        def __getitem__(self, batch_idx: int):
            sl = self.order[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            n = len(sl)
            n_feat = len(MODEL_FEATURES)
            X_batch = np.empty((n, lookback, n_feat), dtype=np.float32)
            for out_i, sample_i in enumerate(sl):
                b_i, row_i = int(seq_refs[sample_i, 0]), int(seq_refs[sample_i, 1])
                X_batch[out_i] = blocks[b_i][row_i - lookback + 1 : row_i + 1]
            X_scaled = scaler.transform(X_batch)
            if y is None:
                return X_scaled
            return X_scaled, y[sl]

        def on_epoch_end(self) -> None:
            if shuffle:
                self.rng.shuffle(self.order)

    return _ScaledWindowSequence()


def _predict_keras_candidate(
    model: Any,
    blocks: list[np.ndarray],
    seq_refs: np.ndarray,
    indices: np.ndarray,
    scaler: RobustScalerParams,
    *,
    batch_size: int = 2048,
) -> np.ndarray:
    gen = _build_scaled_window_sequence(
        blocks,
        seq_refs,
        indices,
        None,
        scaler,
        lookback=LOOKBACK,
        batch_size=batch_size,
        shuffle=False,
    )
    return np.asarray(model.predict(gen, verbose=0), dtype=np.float64).flatten()


def _momentum_baseline_probs(X_tab: np.ndarray, feature_names: list[str]) -> np.ndarray:
    idx_5 = feature_names.index("log_ret_5")
    idx_20 = feature_names.index("log_ret_20")
    idx_rsi = feature_names.index("rsi_14_norm")
    score = 0.50 + 1.5 * X_tab[:, idx_5] + 0.8 * X_tab[:, idx_20] + 0.05 * X_tab[:, idx_rsi]
    return np.clip(score, 0.35, 0.65)


def _train_keras_candidate(
    blocks: list[np.ndarray],
    seq_refs: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    y: np.ndarray,
    scaler: RobustScalerParams,
    *,
    epochs: int = 14,
    batch_size: int = 1024,
):
    import tensorflow as tf
    from tensorflow import keras

    tf.keras.utils.set_random_seed(SEED)
    model = build_causal_sequence_transformer(
        lookback=LOOKBACK,
        n_features=len(MODEL_FEATURES),
        d_model=48,
        num_heads=4,
        d_ff=96,
        num_layers=1,
        dropout=0.35,
        lr=4e-4,
    )
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            min_delta=1e-4,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=5e-5,
        ),
    ]
    tr_gen = _build_scaled_window_sequence(
        blocks, seq_refs, tr_idx, y, scaler, lookback=LOOKBACK, batch_size=batch_size, shuffle=True, seed=SEED
    )
    va_gen = _build_scaled_window_sequence(
        blocks, seq_refs, va_idx, y, scaler, lookback=LOOKBACK, batch_size=batch_size * 2, shuffle=False, seed=SEED
    )
    model.fit(
        tr_gen,
        validation_data=va_gen,
        epochs=epochs,
        callbacks=callbacks,
        verbose=0,
    )
    return model


def _split_internal_purged_tail(
    dates: np.ndarray,
    idx: np.ndarray,
    *,
    val_fraction: float = 0.12,
    embargo_days: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    sub_dates = np.sort(np.unique(dates[idx]))
    cut = max(30, int(len(sub_dates) * (1.0 - val_fraction)))
    tr_end = sub_dates[max(0, cut - embargo_days - 1)]
    va_start = sub_dates[cut]
    tr_sub = idx[dates[idx] <= tr_end]
    va_sub = idx[dates[idx] >= va_start]
    return tr_sub, va_sub


def _optimize_ensemble_weights(oof_preds: dict[str, np.ndarray], y_oof: np.ndarray) -> dict[str, float]:
    """Find non-negative simplex weights minimizing OOF LogLoss + 0.5 * Brier."""
    names = list(oof_preds.keys())
    P = np.column_stack([np.clip(oof_preds[k], 1e-6, 1.0 - 1e-6) for k in names])

    def loss_fn(w: np.ndarray) -> float:
        w = w / np.sum(w)
        blend = np.clip(P @ w, 1e-6, 1.0 - 1e-6)
        ll = -np.mean(y_oof * np.log(blend) + (1.0 - y_oof) * np.log(1.0 - blend))
        brier = np.mean((blend - y_oof) ** 2)
        return float(ll + 0.5 * brier)

    init = np.ones(len(names)) / len(names)
    bounds = [(0.0, 1.0)] * len(names)
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(loss_fn, init, method="SLSQP", bounds=bounds, constraints=cons)
    w_opt = np.where(res.x >= 0.05, res.x, 0.0)
    if np.sum(w_opt) <= 0:
        best_single = min(names, key=lambda k: compute_binary_metrics(y_oof, oof_preds[k])["log_loss"])
        return {best_single: 1.0}
    w_opt = w_opt / np.sum(w_opt)
    return {k: round(float(w), 4) for k, w in zip(names, w_opt) if w > 0}


def _compute_feature_importances(
    ensemble_weights: dict[str, float],
    scaler_params: RobustScalerParams,
    logistic_model: dict[str, Any] | None,
    lgbm_booster: Any | None,
    xgb_booster: Any | None,
    X_tab_sample: np.ndarray,
) -> list[dict[str, Any]]:
    n_feat = len(MODEL_FEATURES)
    agg = np.zeros(n_feat, dtype=np.float64)
    total_w = 0.0

    w_lgb = float(ensemble_weights.get("lgbm", 0.0))
    if w_lgb > 0 and lgbm_booster is not None:
        imp = np.asarray(lgbm_booster.feature_importance(importance_type="gain"), dtype=np.float64)
        if imp.sum() > 0:
            agg += w_lgb * (imp / imp.sum())
            total_w += w_lgb

    w_xgb = float(ensemble_weights.get("xgb", 0.0))
    if w_xgb > 0 and xgb_booster is not None:
        scores = xgb_booster.get_score(importance_type="gain")
        imp = np.array([float(scores.get(f"f{i}", 0.0)) for i in range(n_feat)], dtype=np.float64)
        if imp.sum() > 0:
            agg += w_xgb * (imp / imp.sum())
            total_w += w_xgb

    w_log = float(ensemble_weights.get("logistic", 0.0))
    if w_log > 0 and logistic_model is not None:
        coef = np.abs(np.asarray(logistic_model["coef"], dtype=np.float64))
        std_x = np.std(scaler_params.transform(X_tab_sample), axis=0)
        imp = coef * std_x
        if imp.sum() > 0:
            agg += w_log * (imp / imp.sum())
            total_w += w_log

    if total_w > 0:
        agg /= total_w
    else:
        agg[:] = 1.0 / n_feat

    agg = agg / (agg.sum() + 1e-12)
    order = np.argsort(-agg)
    return [
        {
            "feature": MODEL_FEATURES[int(i)],
            "label": HUMAN_FEATURE_LABELS.get(MODEL_FEATURES[int(i)], MODEL_FEATURES[int(i)]),
            "importance": round(float(agg[int(i)]), 5),
            "importance_pct": round(float(agg[int(i)] * 100.0), 2),
        }
        for i in order
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Aurelius multi-market calibrated ensemble.")
    parser.add_argument("--skip-transformer", action="store_true", help="Skip Keras causal transformer training")
    parser.add_argument("--no-regional-benchmarks", action="store_true", help="Use SPY for all tickers")
    args = parser.parse_args(argv)

    t0 = time.time()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    symbols = list(SYMBOLS)

    print(f"[1/6] Building leak-free multi-market dataset ({len(symbols)} symbols, {START_DATE} -> {END_DATE})...")
    ds = build_ticker_dataset(
        symbols,
        START_DATE,
        END_DATE,
        lookback=LOOKBACK,
        forward_days=FORWARD_DAYS,
        min_abs_return_weight=False,
        include_sequences=False,
        use_regional_benchmarks=not args.no_regional_benchmarks,
    )
    blocks = ds["ticker_feature_blocks"]
    seq_refs = ds["seq_refs"]
    X_tab = ds["X_tab"]
    y = ds["y"]
    markets = ds["markets"]
    dates = pd.to_datetime(ds["dates"])

    pre_holdout_mask = dates <= pd.Timestamp(PRE_HOLDOUT_END)
    holdout_mask = dates >= pd.Timestamp(HOLDOUT_START)
    mkt_summary = ", ".join(f"{m}={c['tickers']}" for m, c in sorted(ds["per_market_counts"].items()))
    print(
        f"    Loaded symbols: {len(ds['per_ticker_counts'])}/{len(symbols)} | "
        f"Markets: {mkt_summary}"
    )
    print(
        f"    Total samples: {len(y)} | Pre-holdout (<= {PRE_HOLDOUT_END}): {int(pre_holdout_mask.sum())} | "
        f"Holdout (>= {HOLDOUT_START}): {int(holdout_mask.sum())}"
    )
    print(
        f"    Base UP rate — Pre-holdout: {y[pre_holdout_mask].mean():.4f} | "
        f"Holdout: {y[holdout_mask].mean():.4f}"
    )

    # ── [2/6] Walk-Forward Purged CV Benchmark ────────────────────────────────
    print("\n[2/6] Running 4-fold purged walk-forward CV benchmark across model families...")
    pre_idx = np.where(pre_holdout_mask)[0]
    pre_dates = ds["dates"][pre_idx]
    folds = purged_walk_forward_splits(pre_dates, n_splits=4, embargo_days=5, min_train_fraction=0.38)
    print(f"    Purged folds generated: {len(folds)}")

    oof_indices: list[np.ndarray] = []
    oof_preds: dict[str, list[np.ndarray]] = {
        "baseline_prior": [],
        "baseline_momentum": [],
        "logistic": [],
        "lgbm": [],
        "xgb": [],
    }
    if not args.skip_transformer:
        oof_preds["transformer"] = []

    for f_i, (tr_rel, va_rel) in enumerate(folds, 1):
        tr_idx = pre_idx[tr_rel]
        va_idx = pre_idx[va_rel]
        tr_sub, es_sub = _split_internal_purged_tail(ds["dates"], tr_idx, val_fraction=0.12, embargo_days=5)

        scaler = RobustScalerParams.fit(X_tab[tr_sub], MODEL_FEATURES)
        X_tab_tr_s = scaler.transform(X_tab[tr_sub])
        X_tab_va_s = scaler.transform(X_tab[va_idx])

        prior = np.full(len(va_idx), float(y[tr_idx].mean()), dtype=np.float64)
        mom = _momentum_baseline_probs(X_tab[va_idx], MODEL_FEATURES)
        log_m = fit_logistic_model(X_tab_tr_s, y[tr_sub], C=0.004)
        p_log = predict_logistic_model(log_m, X_tab_va_s)

        lgb_b = fit_lightgbm_model(
            X_tab[tr_sub], y[tr_sub], X_tab[es_sub], y[es_sub],
            seed=SEED + f_i,
        )
        p_lgb = predict_lightgbm_booster(lgb_b, X_tab[va_idx])

        xgb_b = fit_xgboost_model(
            X_tab[tr_sub], y[tr_sub], X_tab[es_sub], y[es_sub],
            seed=SEED + f_i,
        )
        p_xgb = predict_xgboost_booster(xgb_b, X_tab[va_idx])

        oof_indices.append(va_idx)
        oof_preds["baseline_prior"].append(prior)
        oof_preds["baseline_momentum"].append(mom)
        oof_preds["logistic"].append(p_log)
        oof_preds["lgbm"].append(p_lgb)
        oof_preds["xgb"].append(p_xgb)

        tf_msg = ""
        if not args.skip_transformer:
            tf_m = _train_keras_candidate(
                blocks, seq_refs, tr_sub, es_sub, y, scaler,
                epochs=12, batch_size=1024,
            )
            p_tf = _predict_keras_candidate(tf_m, blocks, seq_refs, va_idx, scaler)
            oof_preds["transformer"].append(p_tf)
            tf_msg = f" | TF_AUC={compute_binary_metrics(y[va_idx], p_tf)['roc_auc']:.4f}"

        d_start = pd.Timestamp(ds["dates"][va_idx[0]]).strftime("%Y-%m-%d")
        d_end = pd.Timestamp(ds["dates"][va_idx[-1]]).strftime("%Y-%m-%d")
        print(
            f"    Fold {f_i} ({d_start}..{d_end}, n={len(va_idx)}): "
            f"LGB_AUC={compute_binary_metrics(y[va_idx], p_lgb)['roc_auc']:.4f} | "
            f"XGB_AUC={compute_binary_metrics(y[va_idx], p_xgb)['roc_auc']:.4f} | "
            f"LOG_AUC={compute_binary_metrics(y[va_idx], p_log)['roc_auc']:.4f}"
            f"{tf_msg}"
        )

    oof_idx_all = np.concatenate(oof_indices)
    y_oof = y[oof_idx_all]
    oof_merged = {k: np.concatenate(v) for k, v in oof_preds.items()}

    cv_benchmark: dict[str, Any] = {}
    print("\n    === Walk-Forward Out-of-Fold Benchmark Summary ===")
    for name, probs in oof_merged.items():
        m = compute_binary_metrics(y_oof, probs)
        cv_benchmark[name] = m
        print(
            f"    {name:18s} | AUC={m['roc_auc']:.4f} | LogLoss={m['log_loss']:.4f} | "
            f"Brier={m['brier_score']:.4f} | ECE={m['ece']:.4f} | BalAcc={m['balanced_accuracy']:.4f}"
        )

    # Calibrate each learned model out-of-fold BEFORE selecting ensemble weights
    # so collapsed/uncalibrated priors cannot hijack LogLoss optimization.
    learned_names = ["logistic", "lgbm", "xgb"] + ([] if args.skip_transformer else ["transformer"])
    learned_candidates = {k: oof_merged[k] for k in learned_names if k in oof_merged}
    eligible_candidates: dict[str, np.ndarray] = {}
    for k, raw_p in learned_candidates.items():
        auc_k = cv_benchmark[k]["roc_auc"]
        if auc_k >= 0.502:
            cal_k = fit_platt_logit_calibrator(y_oof, raw_p)
            eligible_candidates[k] = apply_calibrator(cal_k, raw_p)
        else:
            print(f"    [PRUNE] Dropping '{k}' (OOF ROC-AUC={auc_k:.4f} < 0.502)")

    if not eligible_candidates:
        best_fallback = max(learned_candidates, key=lambda k: cv_benchmark[k]["roc_auc"])
        eligible_candidates = {best_fallback: learned_candidates[best_fallback]}

    opt_weights = _optimize_ensemble_weights(eligible_candidates, y_oof)
    oof_ensemble = np.zeros(len(y_oof), dtype=np.float64)
    for k, w in opt_weights.items():
        oof_ensemble += w * eligible_candidates[k]
    ens_metrics = compute_binary_metrics(y_oof, oof_ensemble)
    cv_benchmark["selected_ensemble"] = ens_metrics
    print(f"\n    Optimized Ensemble Weights: {opt_weights}")
    print(
        f"    {'selected_ensemble':18s} | AUC={ens_metrics['roc_auc']:.4f} | "
        f"LogLoss={ens_metrics['log_loss']:.4f} | Brier={ens_metrics['brier_score']:.4f} | "
        f"ECE={ens_metrics['ece']:.4f} | BalAcc={ens_metrics['balanced_accuracy']:.4f}"
    )

    # Check if single best calibrated model beats ensemble on OOF LogLoss + AUC
    best_single = max(eligible_candidates, key=lambda k: cv_benchmark[k]["roc_auc"])
    best_single_cal_m = compute_binary_metrics(y_oof, eligible_candidates[best_single])
    if best_single_cal_m["log_loss"] <= ens_metrics["log_loss"] - 1e-4 and best_single_cal_m["roc_auc"] >= ens_metrics["roc_auc"]:
        print(f"    Single model '{best_single}' wins OOF LogLoss & AUC; selecting single model.")
        final_weights = {best_single: 1.0}
    else:
        final_weights = opt_weights

    # Compute uncalibrated raw OOF blend of selected components for post-hoc calibration
    oof_raw_blend = np.zeros(len(y_oof), dtype=np.float64)
    for k, w in final_weights.items():
        oof_raw_blend += w * oof_merged[k]

    # ── [3/6] Calibrate & Select 3-State Band on Multi-Regime OOF Predictions ─
    print(f"\n[3/6] Fitting calibrator & decision band on 4-regime OOF predictions (n={len(y_oof)})...")
    calibrator, cal_cv_info = select_best_calibrator(y_oof, oof_raw_blend)
    p_oof_cal = apply_calibrator(calibrator, oof_raw_blend)
    thresholds = select_decision_band(y_oof, p_oof_cal)
    print(f"    Calibrator CV: {cal_cv_info['cv_scores']} -> selected: {cal_cv_info['selected']}")
    print(f"    Calibrator params: {calibrator}")
    print(f"    3-State Decision Band: {thresholds}")

    # ── [4/6] Final Base Model Refit (Strictly <= PRE_HOLDOUT_END) ───────────
    print(f"\n[4/6] Refitting selected components on <= {PRE_HOLDOUT_END}...")
    train_idx = pre_idx
    hold_idx = np.where(holdout_mask)[0]

    tr_sub, es_sub = _split_internal_purged_tail(ds["dates"], train_idx, val_fraction=0.12, embargo_days=5)
    final_scaler = RobustScalerParams.fit(X_tab[tr_sub], MODEL_FEATURES)

    X_tab_tr_s = final_scaler.transform(X_tab[tr_sub])
    X_tab_hold_s = final_scaler.transform(X_tab[hold_idx])

    logistic_model = None
    lgbm_booster = None
    xgb_booster = None
    keras_model = None

    hold_comps: dict[str, np.ndarray] = {}

    if final_weights.get("logistic", 0.0) > 0:
        logistic_model = fit_logistic_model(X_tab_tr_s, y[tr_sub], C=0.004)
        hold_comps["logistic"] = predict_logistic_model(logistic_model, X_tab_hold_s)

    if final_weights.get("lgbm", 0.0) > 0:
        lgbm_booster = fit_lightgbm_model(
            X_tab[tr_sub], y[tr_sub], X_tab[es_sub], y[es_sub],
            seed=SEED,
        )
        hold_comps["lgbm"] = predict_lightgbm_booster(lgbm_booster, X_tab[hold_idx])

    if final_weights.get("xgb", 0.0) > 0:
        xgb_booster = fit_xgboost_model(
            X_tab[tr_sub], y[tr_sub], X_tab[es_sub], y[es_sub],
            seed=SEED,
        )
        hold_comps["xgb"] = predict_xgboost_booster(xgb_booster, X_tab[hold_idx])

    if final_weights.get("transformer", 0.0) > 0:
        keras_model = _train_keras_candidate(
            blocks, seq_refs, tr_sub, es_sub, y, final_scaler,
            epochs=14, batch_size=1024,
        )
        hold_comps["transformer"] = _predict_keras_candidate(
            keras_model, blocks, seq_refs, hold_idx, final_scaler
        )

    p_hold_raw = sum(final_weights[k] * hold_comps[k] for k in final_weights)

    # ── [5/6] Untouched Final Holdout Evaluation ─────────────────────────────
    print(f"\n[5/6] Evaluating FROZEN bundle on untouched holdout ({HOLDOUT_START}..{END_DATE}, n={len(hold_idx)})...")
    p_hold_cal = apply_calibrator(calibrator, p_hold_raw)
    y_hold = y[hold_idx]

    hold_prior = np.full(len(hold_idx), float(y[train_idx].mean()))
    hold_mom = _momentum_baseline_probs(X_tab[hold_idx], MODEL_FEATURES)
    hold_metrics_prior = compute_binary_metrics(y_hold, hold_prior)
    hold_metrics_mom = compute_binary_metrics(y_hold, hold_mom)
    hold_metrics_raw = compute_binary_metrics(y_hold, p_hold_raw)
    hold_metrics_cal = compute_binary_metrics(y_hold, p_hold_cal)

    lo = float(thresholds["lower_threshold"])
    hi = float(thresholds["upper_threshold"])
    up_mask = p_hold_cal >= hi
    dn_mask = p_hold_cal <= lo
    neu_mask = (~up_mask) & (~dn_mask)
    dir_mask = up_mask | dn_mask

    dir_acc = float(((p_hold_cal[dir_mask] >= 0.5).astype(int) == y_hold[dir_mask]).mean()) if dir_mask.any() else 0.5
    up_prec = float(y_hold[up_mask].mean()) if up_mask.any() else 0.5
    dn_prec = float(1.0 - y_hold[dn_mask].mean()) if dn_mask.any() else 0.5

    hold_bins = calibration_bins_report(y_hold, p_hold_cal)
    hold_markets = markets[hold_idx]
    holdout_by_market: dict[str, dict[str, Any]] = {}
    for mkt_name in sorted(set(hold_markets.tolist())):
        m_mask = hold_markets == mkt_name
        if int(m_mask.sum()) >= 20:
            holdout_by_market[str(mkt_name)] = {
                "samples": int(m_mask.sum()),
                **compute_binary_metrics(y_hold[m_mask], p_hold_cal[m_mask]),
            }

    holdout_summary = {
        **hold_metrics_cal,
        "raw_log_loss": hold_metrics_raw["log_loss"],
        "raw_brier_score": hold_metrics_raw["brier_score"],
        "raw_ece": hold_metrics_raw["ece"],
        "baseline_prior": hold_metrics_prior,
        "baseline_momentum": hold_metrics_mom,
        "directional_accuracy": round(dir_acc, 4),
        "up_precision": round(up_prec, 4),
        "down_precision": round(dn_prec, 4),
        "coverage_up": round(float(up_mask.mean()), 4),
        "coverage_down": round(float(dn_mask.mean()), 4),
        "coverage_neutral": round(float(neu_mask.mean()), 4),
        "holdout_samples": int(len(hold_idx)),
        "holdout_start": HOLDOUT_START,
        "holdout_end": pd.Timestamp(ds["dates"][hold_idx[-1]]).strftime("%Y-%m-%d"),
        "by_market": holdout_by_market,
        "calibration_bins": hold_bins,
    }

    print(
        f"    Holdout Prior    | AUC={hold_metrics_prior['roc_auc']:.4f} | LogLoss={hold_metrics_prior['log_loss']:.4f} | Brier={hold_metrics_prior['brier_score']:.4f} | ECE={hold_metrics_prior['ece']:.4f}\n"
        f"    Holdout Momentum | AUC={hold_metrics_mom['roc_auc']:.4f} | LogLoss={hold_metrics_mom['log_loss']:.4f} | Brier={hold_metrics_mom['brier_score']:.4f} | ECE={hold_metrics_mom['ece']:.4f}\n"
        f"    Holdout Raw      | AUC={hold_metrics_raw['roc_auc']:.4f} | LogLoss={hold_metrics_raw['log_loss']:.4f} | Brier={hold_metrics_raw['brier_score']:.4f} | ECE={hold_metrics_raw['ece']:.4f}\n"
        f"    Holdout Calibr.  | AUC={hold_metrics_cal['roc_auc']:.4f} | LogLoss={hold_metrics_cal['log_loss']:.4f} | Brier={hold_metrics_cal['brier_score']:.4f} | ECE={hold_metrics_cal['ece']:.4f}\n"
        f"    3-State Coverage | UP={holdout_summary['coverage_up']*100:.1f}% (prec={up_prec*100:.1f}%) | "
        f"DOWN={holdout_summary['coverage_down']*100:.1f}% (prec={dn_prec*100:.1f}%) | "
        f"NEUTRAL={holdout_summary['coverage_neutral']*100:.1f}% | DirAcc={dir_acc*100:.2f}%"
    )
    if holdout_by_market:
        print("    Holdout Per-Market Metrics:")
        for mkt_name, mm in holdout_by_market.items():
            print(
                f"      {mkt_name:<11} n={mm['samples']:5d}  AUC={mm['roc_auc']:.4f}  "
                f"LogLoss={mm['log_loss']:.4f}  ECE={mm['ece']:.4f}  base={mm['base_rate']:.4f}"
            )
    print("    Holdout Empirical Calibration Bins:")
    for b in hold_bins:
        print(f"      {b['bin']:14s} n={b['count']:5d}  pred={b['mean_pred']:.4f}  emp_up={b['empirical_up_rate']:.4f}  gap={b['abs_gap']:.4f}")

    # ── [6/6] Export Atomic Hash-Verified Bundle ─────────────────────────────
    print("\n[6/6] Exporting atomic, hash-verified production bundle...")
    feat_imps = _compute_feature_importances(
        final_weights,
        final_scaler,
        logistic_model,
        lgbm_booster,
        xgb_booster,
        X_tab[train_idx],
    )

    arch_label = " + ".join(
        {"lgbm": "LightGBM", "xgb": "XGBoost", "logistic": "L2-Logistic", "transformer": "Causal-Transformer"}.get(k, k)
        for k in final_weights
    )
    config_meta = {
        "bundle_version": "3.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "active_model_type": f"Calibrated Ensemble ({arch_label})",
        "lookback": LOOKBACK,
        "forward_days": FORWARD_DAYS,
        "target_definition": f"Close[t+{FORWARD_DAYS}] > Close[t] (split/dividend-adjusted)",
        "features": list(MODEL_FEATURES),
        "num_features": len(MODEL_FEATURES),
        "scaler_type": "RobustScalerClipped",
        "num_stocks": len(ds["per_ticker_counts"]),
        "symbols": list(ds["per_ticker_counts"].keys()),
        "markets": ds["per_market_counts"],
        "universe_path": "data/universe.json",
        "regional_benchmarks": not args.no_regional_benchmarks,
        "train_window": f"{START_DATE} -> {PRE_HOLDOUT_END}",
        "calibration_window": f"4-fold purged OOF (2019 -> {PRE_HOLDOUT_END})",
        "holdout_window": f"{HOLDOUT_START} -> {holdout_summary['holdout_end']}",
        "hyperparameters": {
            "lookback": LOOKBACK,
            "forward_days": FORWARD_DAYS,
            "ensemble_weights": final_weights,
            "calibrator": calibrator["method"],
            "d_model": 48 if final_weights.get("transformer", 0) > 0 else None,
            "num_heads": 4 if final_weights.get("transformer", 0) > 0 else None,
            "num_layers": 1 if final_weights.get("transformer", 0) > 0 else None,
            "dropout": 0.35 if final_weights.get("transformer", 0) > 0 else None,
            "gbdt_max_depth": 3,
        },
        "validation_metrics": {
            "walk_forward_cv": cv_benchmark,
            "calibration_cv": cal_cv_info,
            "holdout": holdout_summary,
        },
        "feature_importances": feat_imps[:12],
        "sentiment_fusion": {
            "method": "bounded_bayesian_log_odds",
            "max_log_odds_shift": 0.25,
            "decoupled_from_price_training": True,
        },
    }

    saved = save_model_bundle(
        base_dir,
        config_meta=config_meta,
        scaler_params=final_scaler,
        calibrator=calibrator,
        decision_thresholds=thresholds,
        ensemble_weights=final_weights,
        logistic_model=logistic_model,
        lgbm_booster=lgbm_booster,
        xgb_booster=xgb_booster,
        keras_model=keras_model,
    )
    print(f"    Saved bundle sha256={saved['bundle_sha256'][:16]}... artifacts={saved['artifacts']}")
    print(f"    Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
