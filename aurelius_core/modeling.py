"""Walk-forward time-series dataset builder, purged CV, and candidate models."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from aurelius_core.features import MODEL_FEATURES, compute_features, extract_model_rows
from aurelius_core.market_data import fetch_training_history
from aurelius_core.universe import infer_market_context


@dataclass
class RobustScalerParams:
    """Version-independent JSON-serializable RobustScaler with outlier clipping."""

    feature_names: list[str]
    center: list[float]
    scale: list[float]
    clip_value: float = 8.0

    @classmethod
    def fit(cls, X: np.ndarray, feature_names: list[str], clip_value: float = 8.0) -> "RobustScalerParams":
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr.reshape(-1, arr.shape[-1])
        q25 = np.nanpercentile(arr, 25, axis=0)
        med = np.nanpercentile(arr, 50, axis=0)
        q75 = np.nanpercentile(arr, 75, axis=0)
        iqr = q75 - q25
        # Fall back to std if IQR is near zero (e.g. binary indicator like spy_above_ma50)
        std = np.nanstd(arr, axis=0)
        scale = np.where(iqr > 1e-6, iqr, np.where(std > 1e-6, std, 1.0))
        return cls(
            feature_names=list(feature_names),
            center=[round(float(x), 8) for x in med],
            scale=[round(float(x), 8) for x in scale],
            clip_value=float(clip_value),
        )

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        c = np.asarray(self.center, dtype=np.float32)
        s = np.asarray(self.scale, dtype=np.float32)
        scaled = (arr - c) / s
        if self.clip_value > 0:
            scaled = np.clip(scaled, -self.clip_value, self.clip_value)
        return np.nan_to_num(scaled, nan=0.0, posinf=self.clip_value, neginf=-self.clip_value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": self.feature_names,
            "center": self.center,
            "scale": self.scale,
            "clip_value": self.clip_value,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RobustScalerParams":
        return cls(
            feature_names=list(d["feature_names"]),
            center=[float(x) for x in d["center"]],
            scale=[float(x) for x in d["scale"]],
            clip_value=float(d.get("clip_value", 8.0)),
        )


def build_ticker_dataset(
    symbols: list[str],
    start_date: str,
    end_date: str,
    *,
    lookback: int = 20,
    forward_days: int = 3,
    min_abs_return_weight: bool = False,
    include_sequences: bool = True,
    use_regional_benchmarks: bool = True,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Build strictly leak-free per-ticker sequences and tabular snapshots sorted by date."""
    # Fetch ~130 calendar days earlier so 60-trading-day warmup lands cleanly before start_date
    warmup_start = (pd.Timestamp(start_date) - pd.Timedelta(days=130)).strftime("%Y-%m-%d")

    contexts = {sym: infer_market_context(sym) for sym in symbols}
    bench_syms: list[str] = ["SPY"]
    if use_regional_benchmarks:
        for ctx in contexts.values():
            for cand in (ctx["benchmark"], ctx.get("fallback_benchmark")):
                if cand and cand not in bench_syms:
                    bench_syms.append(str(cand))

    def _fetch_bm(bm_sym: str) -> tuple[str, pd.DataFrame]:
        return bm_sym, fetch_training_history(bm_sym, warmup_start, end_date, allow_zero_volume=True)

    bench_frames: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=min(6, len(bench_syms) + 1)) as pool:
        vix_fut = pool.submit(fetch_training_history, "^VIX", warmup_start, end_date, allow_zero_volume=True)
        bm_futs = [pool.submit(_fetch_bm, bm) for bm in bench_syms]
        vix_df = vix_fut.result()
        for fut in bm_futs:
            bm_sym, bm_df = fut.result()
            if bm_df is not None and len(bm_df) >= 60:
                bench_frames[bm_sym] = bm_df

    def _fetch_sym(sym: str) -> tuple[str, pd.DataFrame]:
        return sym, fetch_training_history(sym, warmup_start, end_date)

    raw_frames: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(symbols)))) as pool:
        for sym, raw in pool.map(_fetch_sym, symbols):
            raw_frames[sym] = raw

    seq_list: list[np.ndarray] = []
    tab_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    ret_list: list[np.ndarray] = []
    vol_list: list[np.ndarray] = []
    date_list: list[np.ndarray] = []
    ticker_list: list[np.ndarray] = []
    market_list: list[np.ndarray] = []
    ticker_feature_blocks: list[np.ndarray] = []
    seq_ref_list: list[np.ndarray] = []
    per_ticker_counts: dict[str, dict[str, Any]] = {}
    per_market_counts: dict[str, dict[str, int]] = {}

    start_ts = pd.Timestamp(start_date)

    for sym in symbols:
        raw = raw_frames.get(sym, pd.DataFrame())
        if raw.empty or len(raw) < 120:
            print(f"    [SKIP] {sym}: insufficient bars ({len(raw)})")
            continue

        ctx = contexts[sym]
        if use_regional_benchmarks:
            bm_choice = ctx["benchmark"]
            bench_df = bench_frames.get(bm_choice)
            if bench_df is None and ctx.get("fallback_benchmark"):
                bm_choice = str(ctx["fallback_benchmark"])
                bench_df = bench_frames.get(bm_choice)
            if bench_df is None:
                bm_choice = "SPY"
                bench_df = bench_frames.get("SPY")
            shift_bench = int(ctx["shift_bench_days"]) if bm_choice in {"SPY", "QQQ", "EFA", "URTH"} and ctx["market"] not in {"US", "Canada", "Crypto"} else 0
            shift_vix = int(ctx["shift_vix_days"])
        else:
            bm_choice = "SPY"
            bench_df = bench_frames.get("SPY")
            shift_bench = 0
            shift_vix = 0

        feat_df = compute_features(
            raw,
            spy_df=bench_df,
            vix_df=vix_df,
            shift_bench_days=shift_bench,
            shift_vix_days=shift_vix,
        )
        feat_df["fwd_ret"] = feat_df["Close"].shift(-forward_days) / feat_df["Close"] - 1.0
        clean = extract_model_rows(feat_df)
        clean = clean.dropna(subset=["fwd_ret"]).reset_index(drop=True)
        if len(clean) <= lookback + 10:
            print(f"    [SKIP] {sym}: insufficient post-warmup rows ({len(clean)})")
            continue

        fv = clean[MODEL_FEATURES].to_numpy(dtype=np.float32)
        rets = clean["fwd_ret"].to_numpy(dtype=np.float32)
        vols = clean["vol_20"].to_numpy(dtype=np.float32)
        dts = pd.to_datetime(clean["Date"]).to_numpy()
        targets = (rets > 0.0).astype(np.int32)

        block_idx = len(ticker_feature_blocks)
        sym_seqs, sym_tabs, sym_y, sym_r, sym_v, sym_d, sym_refs = [], [], [], [], [], [], []
        for idx in range(lookback - 1, len(clean)):
            if pd.Timestamp(dts[idx]) < start_ts:
                continue
            if include_sequences:
                sym_seqs.append(fv[idx - lookback + 1 : idx + 1])
            sym_refs.append((block_idx, idx))
            sym_tabs.append(fv[idx])
            sym_y.append(targets[idx])
            sym_r.append(rets[idx])
            sym_v.append(vols[idx])
            sym_d.append(dts[idx])

        if not sym_y:
            continue

        ticker_feature_blocks.append(fv)
        s_y = np.asarray(sym_y, dtype=np.int32)
        mkt = str(ctx["market"])
        per_ticker_counts[sym] = {
            "rows": int(len(s_y)),
            "up": int(s_y.sum()),
            "down": int((s_y == 0).sum()),
            "market": mkt,
            "benchmark": bm_choice,
        }
        mkt_stat = per_market_counts.setdefault(mkt, {"tickers": 0, "rows": 0})
        mkt_stat["tickers"] += 1
        mkt_stat["rows"] += int(len(s_y))

        if include_sequences:
            seq_list.append(np.asarray(sym_seqs, dtype=np.float32))
        seq_ref_list.append(np.asarray(sym_refs, dtype=np.int32))
        tab_list.append(np.asarray(sym_tabs, dtype=np.float32))
        y_list.append(s_y)
        ret_list.append(np.asarray(sym_r, dtype=np.float32))
        vol_list.append(np.asarray(sym_v, dtype=np.float32))
        date_list.append(np.asarray(sym_d))
        ticker_list.append(np.asarray([sym] * len(s_y), dtype=object))
        market_list.append(np.asarray([mkt] * len(s_y), dtype=object))

    if not tab_list:
        raise RuntimeError("No valid training rows built across symbol universe")

    X_seq = np.concatenate(seq_list, axis=0) if include_sequences and seq_list else None
    X_tab = np.concatenate(tab_list, axis=0)
    seq_refs = np.concatenate(seq_ref_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    fwd_ret = np.concatenate(ret_list, axis=0)
    vol_20 = np.concatenate(vol_list, axis=0)
    dates = np.concatenate(date_list, axis=0)
    tickers = np.concatenate(ticker_list, axis=0)
    markets = np.concatenate(market_list, axis=0)

    # Sort strictly chronologically (with ticker tiebreaker for determinism)
    order = np.lexsort((tickers, dates))
    if X_seq is not None:
        X_seq = X_seq[order]
    X_tab = X_tab[order]
    seq_refs = seq_refs[order]
    y = y[order]
    fwd_ret = fwd_ret[order]
    vol_20 = vol_20[order]
    dates = dates[order]
    tickers = tickers[order]
    markets = markets[order]

    # Optional magnitude/noise weighting used ONLY on training rows (never eval)
    if min_abs_return_weight:
        exp_move = np.maximum(vol_20 * math.sqrt(forward_days), 1e-3)
        weights = np.clip(np.abs(fwd_ret) / exp_move, 0.25, 2.0).astype(np.float32)
    else:
        weights = np.ones(len(y), dtype=np.float32)

    return {
        "X_seq": X_seq,
        "X_tab": X_tab,
        "ticker_feature_blocks": ticker_feature_blocks,
        "seq_refs": seq_refs,
        "y": y,
        "fwd_ret": fwd_ret,
        "vol_20": vol_20,
        "sample_weight": weights,
        "dates": dates,
        "tickers": tickers,
        "markets": markets,
        "per_ticker_counts": per_ticker_counts,
        "per_market_counts": per_market_counts,
        "feature_names": list(MODEL_FEATURES),
    }


def purged_walk_forward_splits(
    dates: np.ndarray,
    *,
    n_splits: int = 4,
    embargo_days: int = 5,
    min_train_fraction: float = 0.40,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate expanding chronological walk-forward folds with target-horizon purge/embargo."""
    unique_dates = np.sort(np.unique(dates))
    n_dates = len(unique_dates)
    start_idx = int(n_dates * min_train_fraction)
    rem = n_dates - start_idx
    val_len = max(20, rem // n_splits)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in range(n_splits):
        val_start_i = start_idx + fold * val_len
        val_end_i = (start_idx + (fold + 1) * val_len) if fold < n_splits - 1 else n_dates
        train_end_i = val_start_i - embargo_days
        if train_end_i <= 40 or val_start_i >= val_end_i:
            continue

        train_cutoff = unique_dates[train_end_i - 1]
        val_start_dt = unique_dates[val_start_i]
        val_end_dt = unique_dates[val_end_i - 1]

        tr_idx = np.where(dates <= train_cutoff)[0]
        va_idx = np.where((dates >= val_start_dt) & (dates <= val_end_dt))[0]
        if len(tr_idx) > 0 and len(va_idx) > 0:
            folds.append((tr_idx, va_idx))
    return folds


def fit_logistic_model(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    *,
    C: float = 0.05,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs")
    clf.fit(X_train_scaled, y_train, sample_weight=sample_weight)
    return {
        "C": float(C),
        "coef": [round(float(w), 8) for w in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 8),
    }


def predict_logistic_model(model_dict: dict[str, Any], X_scaled: np.ndarray) -> np.ndarray:
    coef = np.asarray(model_dict["coef"], dtype=np.float64)
    intercept = float(model_dict["intercept"])
    z = np.clip(X_scaled @ coef + intercept, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_lightgbm_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    seed: int = 42,
):
    import lightgbm as lgb

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.02,
        num_leaves=10,
        max_depth=3,
        min_child_samples=220,
        subsample=0.75,
        subsample_freq=1,
        colsample_bytree=0.50,
        reg_alpha=3.0,
        reg_lambda=15.0,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weight,
        eval_set=[(X_val, y_val)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    return model.booster_


def predict_lightgbm_booster(booster: Any, X: np.ndarray) -> np.ndarray:
    return np.asarray(booster.predict(X), dtype=np.float64)


def fit_xgboost_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    seed: int = 42,
):
    import xgboost as xgb

    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=500,
        learning_rate=0.02,
        max_depth=3,
        min_child_weight=120,
        subsample=0.75,
        colsample_bytree=0.50,
        reg_alpha=3.0,
        reg_lambda=15.0,
        tree_method="hist",
        early_stopping_rounds=35,
        random_state=seed,
        n_jobs=1,
    )
    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weight,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model.get_booster()


def predict_xgboost_booster(booster: Any, X: np.ndarray) -> np.ndarray:
    import xgboost as xgb

    dm = xgb.DMatrix(X)
    return np.asarray(booster.predict(dm), dtype=np.float64)


def build_causal_sequence_transformer(
    lookback: int,
    n_features: int,
    *,
    d_model: int = 48,
    num_heads: int = 4,
    d_ff: int = 96,
    num_layers: int = 1,
    dropout: float = 0.35,
    lr: float = 4e-4,
):
    """Build compact causal Conv1D + Causal Multi-Head Attention network using standard Keras layers."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    inp = keras.Input(shape=(lookback, n_features), name="sequence_input")
    x = layers.Conv1D(d_model, kernel_size=3, padding="causal", activation="gelu")(inp)
    x = layers.Conv1D(d_model, kernel_size=5, padding="causal", activation="gelu")(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.Dropout(dropout)(x)

    key_dim = max(8, d_model // num_heads)
    for idx in range(num_layers):
        x_norm = layers.LayerNormalization(epsilon=1e-6, name=f"attn_norm_{idx}")(x)
        attn_out = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=key_dim,
            dropout=dropout * 0.5,
            name=f"causal_mha_{idx}",
        )(x_norm, x_norm, use_causal_mask=True)
        x = layers.Add()([x, layers.Dropout(dropout)(attn_out)])

        ffn_norm = layers.LayerNormalization(epsilon=1e-6, name=f"ffn_norm_{idx}")(x)
        ffn_out = layers.Dense(d_ff, activation="gelu")(ffn_norm)
        ffn_out = layers.Dropout(dropout)(ffn_out)
        ffn_out = layers.Dense(d_model)(ffn_out)
        x = layers.Add()([x, layers.Dropout(dropout)(ffn_out)])

    x = layers.LayerNormalization(epsilon=1e-6)(x)
    # Fuse final causal timestep state with temporal average context (zero Lambda layers)
    last_step = layers.Flatten()(layers.Cropping1D(cropping=(lookback - 1, 0))(x))
    pooled = layers.GlobalAveragePooling1D()(x)
    rep = layers.Concatenate()([last_step, pooled])
    rep = layers.Dropout(dropout)(rep)
    rep = layers.Dense(32, activation="gelu")(rep)
    rep = layers.Dropout(dropout * 0.5)(rep)
    out = layers.Dense(1, activation="sigmoid", name="prob_up")(rep)

    model = keras.Model(inputs=inp, outputs=out, name="aurelius_causal_transformer")
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-3, clipnorm=1.0),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"],
    )
    return model
