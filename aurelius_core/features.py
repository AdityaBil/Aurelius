"""Single-source-of-truth stationary feature engineering for Aurelius.

Imported by both training (`train.py`) and live inference (`app.py`) to
guarantee strict bit-for-bit train-serve parity with zero look-ahead leakage
and complete scale invariance across stock prices, splits, and regimes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_SCHEMA_VERSION = "3.0.0"
DEFAULT_LOOKBACK = 20
DEFAULT_FORWARD_DAYS = 3

# Strictly scale-invariant, stationary, causal features (zero raw dollar levels,
# zero raw share counts, zero unbounded cumulative sums).
MODEL_FEATURES: list[str] = [
    # Multi-horizon log returns
    "log_ret_1",
    "log_ret_2",
    "log_ret_5",
    "log_ret_10",
    "log_ret_20",
    "log_ret_60",
    # Volatility-normalized returns
    "vol_norm_ret_1",
    "vol_norm_ret_5",
    "vol_norm_ret_20",
    # Scale-invariant candle geometry & overnight gap
    "hl_range_pct",
    "co_ret",
    "candle_body_atr",
    "upper_wick_atr",
    "lower_wick_atr",
    "gap_ret",
    # Trend & moving-average structure (ratios / slopes only)
    "close_ma5_ratio",
    "close_ma10_ratio",
    "close_ma20_ratio",
    "close_ma50_ratio",
    "ma5_ma20_spread",
    "ma20_ma50_spread",
    "ma_alignment",
    "ema_slope_5",
    "ema_slope_20",
    # Normalized momentum & bounded oscillators
    "macd_pct",
    "macd_hist_atr",
    "rsi_7_norm",
    "rsi_14_norm",
    "rsi_momentum",
    "stoch_k_norm",
    "stoch_d_norm",
    "cci_20_norm",
    "bb_width",
    "bb_pos",
    # Rolling price range & streaks
    "dist_from_high_20",
    "dist_from_low_20",
    "price_range_pos_20",
    "up_days_5",
    "consec_down_norm",
    # Multi-scale realized volatility
    "vol_5",
    "vol_20",
    "vol_60",
    "vol_ratio_5_20",
    "vol_ratio_20_60",
    "atr_ratio",
    "parkinson_vol_20",
    # Stationary volume & rolling flow
    "log_vol_ratio_10",
    "vol_z_20",
    "obv_slope_10",
    "vpt_flow_20",
    # Cross-asset & market-regime context (SPY & ^VIX, strictly causal)
    "spy_ret_1",
    "spy_ret_5",
    "spy_ret_20",
    "rel_ret_1",
    "rel_ret_5",
    "rel_ret_20",
    "spy_above_ma50",
    "beta_60",
    "excess_mom_20",
    "vix_level",
    "vix_chg_5",
    "vix_z_60",
]

HUMAN_FEATURE_LABELS: dict[str, str] = {
    "log_ret_1": "1D Log Return",
    "log_ret_2": "2D Log Return",
    "log_ret_5": "5D Momentum Return",
    "log_ret_10": "10D Momentum Return",
    "log_ret_20": "20D Trend Return",
    "log_ret_60": "60D Trend Return",
    "vol_norm_ret_1": "1D Vol-Adjusted Return",
    "vol_norm_ret_5": "5D Vol-Adjusted Return",
    "vol_norm_ret_20": "20D Vol-Adjusted Return",
    "hl_range_pct": "Intraday Range / Close",
    "co_ret": "Intraday Close/Open Return",
    "candle_body_atr": "Candle Body / ATR(14)",
    "upper_wick_atr": "Upper Wick / ATR(14)",
    "lower_wick_atr": "Lower Wick / ATR(14)",
    "gap_ret": "Overnight Gap Return",
    "close_ma5_ratio": "Price vs MA(5)",
    "close_ma10_ratio": "Price vs MA(10)",
    "close_ma20_ratio": "Price vs MA(20)",
    "close_ma50_ratio": "Price vs MA(50)",
    "ma5_ma20_spread": "MA(5) / MA(20) Spread",
    "ma20_ma50_spread": "MA(20) / MA(50) Spread",
    "ma_alignment": "Moving Average Alignment",
    "ema_slope_5": "EMA(5) Slope",
    "ema_slope_20": "EMA(20) Slope",
    "macd_pct": "Normalized MACD",
    "macd_hist_atr": "MACD Histogram / ATR",
    "rsi_7_norm": "Wilder RSI(7)",
    "rsi_14_norm": "Wilder RSI(14)",
    "rsi_momentum": "RSI(14) 3D Momentum",
    "stoch_k_norm": "Stochastic %K(14)",
    "stoch_d_norm": "Stochastic %D(3)",
    "cci_20_norm": "Typical-Price CCI(20)",
    "bb_width": "Bollinger Band Width",
    "bb_pos": "Bollinger %B Position",
    "dist_from_high_20": "Distance from 20D High",
    "dist_from_low_20": "Distance from 20D Low",
    "price_range_pos_20": "20D Range Position",
    "up_days_5": "5D Positive Sessions",
    "consec_down_norm": "Consecutive Down Days",
    "vol_5": "5D Realized Volatility",
    "vol_20": "20D Realized Volatility",
    "vol_60": "60D Realized Volatility",
    "vol_ratio_5_20": "5D / 20D Vol Ratio",
    "vol_ratio_20_60": "20D / 60D Vol Ratio",
    "atr_ratio": "ATR(14) / Close",
    "parkinson_vol_20": "20D Parkinson Volatility",
    "log_vol_ratio_10": "10D Log Volume Ratio",
    "vol_z_20": "20D Volume Z-Score",
    "obv_slope_10": "10D Rolling OBV Slope",
    "vpt_flow_20": "20D Rolling VPT Flow",
    "spy_ret_1": "SPY 1D Return",
    "spy_ret_5": "SPY 5D Return",
    "spy_ret_20": "SPY 20D Return",
    "rel_ret_1": "1D Excess Return vs SPY",
    "rel_ret_5": "5D Excess Return vs SPY",
    "rel_ret_20": "20D Excess Return vs SPY",
    "spy_above_ma50": "SPY Above 50D Regime",
    "beta_60": "60D Market Beta (vs SPY)",
    "excess_mom_20": "Beta-Adjusted 20D Alpha",
    "vix_level": "VIX Level",
    "vix_chg_5": "5D VIX Change",
    "vix_z_60": "60D VIX Z-Score",
}


def normalize_ohlcv_frame(
    df: pd.DataFrame,
    *,
    allow_zero_volume: bool = False,
    exchange_tz: str | None = None,
) -> pd.DataFrame:
    """Normalize raw OHLCV data into sorted, split/dividend-consistent daily bars."""
    if df is None or df.empty:
        return pd.DataFrame()

    work = df.copy()
    if isinstance(work.columns, pd.MultiIndex):
        wanted = {"Open", "High", "Low", "Close", "Adj Close", "Volume", "Date", "Datetime"}
        flattened = []
        for col in work.columns:
            parts = [str(p) for p in col if str(p) != ""]
            flattened.append(next((p for p in parts if p in wanted), parts[0]))
        work.columns = flattened

    if "Date" not in work.columns and "Datetime" not in work.columns:
        if isinstance(work.index, pd.DatetimeIndex) or work.index.name:
            work = work.reset_index()

    if "Datetime" in work.columns and "Date" not in work.columns:
        work = work.rename(columns={"Datetime": "Date"})
    if "Date" not in work.columns and len(work.columns) > 0:
        work = work.rename(columns={work.columns[0]: "Date"})

    # Deduplicate columns if Yahoo returns duplicates
    work = work.loc[:, ~work.columns.duplicated()].copy()

    required = ["Date", "Open", "High", "Low", "Close", "Volume"]
    if any(col not in work.columns for col in required):
        return pd.DataFrame()

    # If Adj Close is provided alongside unadjusted Close, scale OHLC consistently.
    if "Adj Close" in work.columns:
        close_num = pd.to_numeric(work["Close"], errors="coerce")
        adj_num = pd.to_numeric(work["Adj Close"], errors="coerce")
        ratio = np.where((close_num > 0) & np.isfinite(adj_num), adj_num / close_num, 1.0)
        for col in ("Open", "High", "Low", "Close"):
            work[col] = pd.to_numeric(work[col], errors="coerce") * ratio
    else:
        for col in ("Open", "High", "Low", "Close"):
            work[col] = pd.to_numeric(work[col], errors="coerce")

    work["Volume"] = pd.to_numeric(work["Volume"], errors="coerce")
    if allow_zero_volume:
        work["Volume"] = work["Volume"].fillna(0.0)

    dt = pd.to_datetime(work["Date"], errors="coerce", utc=True)
    if exchange_tz:
        try:
            dt = dt.dt.tz_convert(exchange_tz)
        except Exception:
            pass
    work["Date"] = dt.dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")

    work = work[required].dropna(subset=["Date", "Open", "High", "Low", "Close"])
    work = work[work["Close"] > 0]
    work["Volume"] = work["Volume"].fillna(0.0).clip(lower=0.0)
    work = (
        work.sort_values("Date")
        .drop_duplicates(subset=["Date"], keep="last")
        .reset_index(drop=True)
    )
    return work


def compute_wilder_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's smoothed Relative Strength Index (0-100)."""
    delta = prices.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Handle all-gain / all-loss edge cases cleanly
    rsi = rsi.where(avg_loss > 0, np.where(avg_gain > 0, 100.0, 50.0))
    return rsi.clip(0.0, 100.0)


def compute_cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    """Compute Commodity Channel Index using Typical Price and Mean Absolute Deviation."""
    tp = (high + low + close) / 3.0
    ma = tp.rolling(period, min_periods=period).mean()
    mad = tp.rolling(period, min_periods=period).apply(
        lambda x: np.mean(np.abs(x - np.mean(x))),
        raw=True,
    )
    cci = (tp - ma) / (0.015 * mad + 1e-9)
    return cci.clip(-400.0, 400.0)


def _align_benchmark(
    dates: pd.Series,
    bench_df: pd.DataFrame | None,
    prefix: str,
    shift_days: int = 0,
) -> pd.DataFrame:
    """Strictly causal backward alignment of benchmark Close series onto target dates."""
    out = pd.DataFrame(
        {"Date": pd.to_datetime(dates).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")}
    )
    if bench_df is None or bench_df.empty or "Close" not in bench_df.columns:
        out[f"{prefix}_close"] = np.nan
        return out

    b = bench_df[["Date", "Close"]].dropna().copy()
    b["Date"] = pd.to_datetime(b["Date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    if shift_days > 0:
        b["Date"] = (b["Date"] + pd.Timedelta(days=int(shift_days))).astype("datetime64[ns]")
    b = b.sort_values("Date").drop_duplicates("Date", keep="last")
    b = b.rename(columns={"Close": f"{prefix}_close"})

    merged = pd.merge_asof(
        out.sort_values("Date"),
        b,
        on="Date",
        direction="backward",
    )
    return merged


def compute_features(
    df: pd.DataFrame,
    spy_df: pd.DataFrame | None = None,
    vix_df: pd.DataFrame | None = None,
    *,
    shift_bench_days: int = 0,
    shift_vix_days: int = 0,
) -> pd.DataFrame:
    """Compute deterministic stationary features and UI diagnostics from OHLCV bars."""
    eps = 1e-9
    work = normalize_ohlcv_frame(df, allow_zero_volume=True)
    if work.empty:
        return work

    close = work["Close"].astype(float)
    high = work["High"].astype(float)
    low = work["Low"].astype(float)
    open_ = work["Open"].astype(float)
    volume = work["Volume"].astype(float)

    # ── Multi-horizon log returns ─────────────────────────────────────────────
    log_close = np.log(close.clip(lower=eps))
    work["log_ret_1"] = log_close.diff(1)
    work["log_ret_2"] = log_close.diff(2)
    work["log_ret_5"] = log_close.diff(5)
    work["log_ret_10"] = log_close.diff(10)
    work["log_ret_20"] = log_close.diff(20)
    work["log_ret_60"] = log_close.diff(60)

    # ── Volatility & ATR ──────────────────────────────────────────────────────
    work["vol_5"] = work["log_ret_1"].rolling(5, min_periods=5).std()
    work["vol_20"] = work["log_ret_1"].rolling(20, min_periods=20).std()
    work["vol_60"] = work["log_ret_1"].rolling(60, min_periods=60).std()
    work["vol_ratio_5_20"] = (work["vol_5"] / (work["vol_20"] + 1e-6)).clip(0.1, 5.0)
    work["vol_ratio_20_60"] = (work["vol_20"] / (work["vol_60"] + 1e-6)).clip(0.1, 5.0)

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()
    work["atr_ratio"] = atr14 / (close + eps)

    hl_log_sq = (np.log((high.clip(lower=eps)) / (low.clip(lower=eps)))) ** 2
    work["parkinson_vol_20"] = np.sqrt(
        (hl_log_sq.rolling(20, min_periods=20).mean() / (4.0 * np.log(2.0))).clip(lower=0.0)
    )

    # Volatility-normalized returns
    v20_safe = work["vol_20"].clip(lower=1e-4)
    work["vol_norm_ret_1"] = (work["log_ret_1"] / v20_safe).clip(-6.0, 6.0)
    work["vol_norm_ret_5"] = (work["log_ret_5"] / (v20_safe * np.sqrt(5.0))).clip(-6.0, 6.0)
    work["vol_norm_ret_20"] = (work["log_ret_20"] / (v20_safe * np.sqrt(20.0))).clip(-6.0, 6.0)

    # ── Scale-invariant candle geometry & gaps ────────────────────────────────
    atr_safe = atr14.clip(lower=close * 1e-4)
    work["hl_range_pct"] = ((high - low) / (close + eps)).clip(0.0, 0.5)
    work["co_ret"] = np.log((close.clip(lower=eps)) / (open_.clip(lower=eps))).clip(-0.5, 0.5)
    work["candle_body_atr"] = ((close - open_) / (atr_safe + eps)).clip(-5.0, 5.0)
    work["upper_wick_atr"] = ((high - np.maximum(open_, close)) / (atr_safe + eps)).clip(0.0, 5.0)
    work["lower_wick_atr"] = ((np.minimum(open_, close) - low) / (atr_safe + eps)).clip(0.0, 5.0)
    work["gap_ret"] = np.log((open_.clip(lower=eps)) / (close.shift(1).clip(lower=eps))).clip(-0.5, 0.5)

    # ── Trend & Moving-Average structure (ratios only) ────────────────────────
    ma5 = close.rolling(5, min_periods=5).mean()
    ma10 = close.rolling(10, min_periods=10).mean()
    ma20 = close.rolling(20, min_periods=20).mean()
    ma50 = close.rolling(50, min_periods=50).mean()

    work["close_ma5_ratio"] = close / (ma5 + eps) - 1.0
    work["close_ma10_ratio"] = close / (ma10 + eps) - 1.0
    work["close_ma20_ratio"] = close / (ma20 + eps) - 1.0
    work["close_ma50_ratio"] = close / (ma50 + eps) - 1.0
    work["ma5_ma20_spread"] = ma5 / (ma20 + eps) - 1.0
    work["ma20_ma50_spread"] = ma20 / (ma50 + eps) - 1.0
    work["ma_alignment"] = (
        (ma5 > ma10).astype(float)
        + (ma10 > ma20).astype(float)
        + (ma20 > ma50).astype(float)
        + (ma5 > ma50).astype(float)
    ) / 4.0

    ema5 = close.ewm(span=5, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    work["ema_slope_5"] = ema5.pct_change(3).clip(-0.5, 0.5)
    work["ema_slope_20"] = ema20.pct_change(5).clip(-0.5, 0.5)

    # ── Normalized MACD & Oscillators ─────────────────────────────────────────
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal
    work["MACD"] = macd  # Preserved for backward-compatible API diagnostic display
    work["macd_pct"] = (macd / (close + eps)).clip(-0.5, 0.5)
    work["macd_hist_atr"] = (macd_hist / (atr_safe + eps)).clip(-5.0, 5.0)

    rsi7 = compute_wilder_rsi(close, 7)
    rsi14 = compute_wilder_rsi(close, 14)
    work["RSI_7"] = rsi7
    work["RSI_14"] = rsi14
    work["rsi_7_norm"] = (rsi7 - 50.0) / 50.0
    work["rsi_14_norm"] = (rsi14 - 50.0) / 50.0
    work["rsi_momentum"] = (rsi14 - rsi14.shift(3)) / 50.0

    low14 = low.rolling(14, min_periods=14).min()
    high14 = high.rolling(14, min_periods=14).max()
    stoch_k = 100.0 * (close - low14) / (high14 - low14 + eps)
    stoch_k = stoch_k.where((high14 - low14) > 0, 50.0).clip(0.0, 100.0)
    stoch_d = stoch_k.rolling(3, min_periods=3).mean()
    work["stoch_k_norm"] = (stoch_k - 50.0) / 50.0
    work["stoch_d_norm"] = (stoch_d - 50.0) / 50.0

    cci20 = compute_cci(high, low, close, 20)
    work["cci_20_norm"] = cci20 / 100.0

    bb_mid = ma20
    bb_std = close.rolling(20, min_periods=20).std()
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    work["BB_width"] = ((bb_upper - bb_lower) / (bb_mid + eps)).clip(0.0, 1.5)
    work["bb_width"] = work["BB_width"]
    work["bb_pos"] = ((close - bb_lower) / (bb_upper - bb_lower + eps)).clip(-0.5, 1.5)

    # ── Rolling price position & streaks ──────────────────────────────────────
    rolling_high_20 = close.rolling(20, min_periods=20).max()
    rolling_low_20 = close.rolling(20, min_periods=20).min()
    work["dist_from_high_20"] = close / (rolling_high_20 + eps) - 1.0
    work["dist_from_low_20"] = close / (rolling_low_20 + eps) - 1.0
    work["price_range_pos_20"] = (
        (close - rolling_low_20) / (rolling_high_20 - rolling_low_20 + eps)
    ).where((rolling_high_20 - rolling_low_20) > 0, 0.5).clip(0.0, 1.0)
    work["up_days_5"] = (close.diff() > 0).astype(float).rolling(5, min_periods=5).mean()

    down_bar = (close.diff() < 0).astype(int)
    groups = (down_bar != down_bar.shift(1)).cumsum()
    consec_down = down_bar.groupby(groups).cumsum() * down_bar
    work["consec_down_norm"] = consec_down.clip(0, 10).astype(float) / 10.0

    # ── Stationary volume & rolling flow (no unbounded cumsum) ────────────────
    vol_ma10 = volume.rolling(10, min_periods=10).mean()
    work["Volume_Ratio"] = np.where(vol_ma10 > 0, volume / (vol_ma10 + eps), 1.0)
    work["Volume_Ratio"] = pd.Series(work["Volume_Ratio"], index=work.index).clip(0.0, 10.0)

    log_vol = np.log1p(volume)
    log_vol_ma10 = log_vol.rolling(10, min_periods=10).mean()
    log_vol_ma20 = log_vol.rolling(20, min_periods=20).mean()
    log_vol_std20 = log_vol.rolling(20, min_periods=20).std()
    work["log_vol_ratio_10"] = (log_vol - log_vol_ma10).clip(-4.0, 4.0)
    work["vol_z_20"] = (
        (log_vol - log_vol_ma20) / (log_vol_std20.replace(0.0, np.nan) + 1e-6)
    ).fillna(0.0).clip(-5.0, 5.0)

    vol_sum20 = volume.rolling(20, min_periods=20).sum()
    signed_vol = np.sign(work["log_ret_1"].fillna(0.0)) * volume
    work["obv_slope_10"] = np.where(
        vol_sum20 > 0,
        signed_vol.rolling(10, min_periods=10).sum() / (vol_sum20 + eps),
        0.0,
    )
    work["obv_slope_10"] = pd.Series(work["obv_slope_10"], index=work.index).clip(-1.0, 1.0)

    vol_mean20 = volume.rolling(20, min_periods=20).mean()
    vpt_raw_5 = (work["log_ret_1"] * volume).rolling(5, min_periods=5).sum()
    work["vpt_flow_20"] = np.where(
        vol_mean20 > 0,
        vpt_raw_5 / ((vol_mean20 + eps) * (v20_safe * 5.0)),
        0.0,
    )
    work["vpt_flow_20"] = pd.Series(work["vpt_flow_20"], index=work.index).clip(-4.0, 4.0)

    # ── Cross-asset & market regime context (regional benchmark & ^VIX, causal) ──
    spy_aligned = _align_benchmark(work["Date"], spy_df, "spy", shift_days=shift_bench_days)
    vix_aligned = _align_benchmark(work["Date"], vix_df, "vix", shift_days=shift_vix_days)

    spy_avail = spy_aligned["spy_close"].notna().sum() >= 60
    vix_avail = vix_aligned["vix_close"].notna().sum() >= 60
    work["benchmark_available"] = bool(spy_avail)

    if spy_avail:
        spy_c = spy_aligned["spy_close"].ffill()
        spy_log = np.log(spy_c.clip(lower=eps))
        work["spy_ret_1"] = spy_log.diff(1).fillna(0.0).clip(-0.3, 0.3)
        work["spy_ret_5"] = spy_log.diff(5).fillna(0.0).clip(-0.5, 0.5)
        work["spy_ret_20"] = spy_log.diff(20).fillna(0.0).clip(-0.8, 0.8)
        work["rel_ret_1"] = (work["log_ret_1"] - work["spy_ret_1"]).clip(-0.5, 0.5)
        work["rel_ret_5"] = (work["log_ret_5"] - work["spy_ret_5"]).clip(-0.8, 0.8)
        work["rel_ret_20"] = (work["log_ret_20"] - work["spy_ret_20"]).clip(-1.5, 1.5)
        spy_ma50 = spy_c.rolling(50, min_periods=20).mean()
        work["spy_above_ma50"] = (spy_c > spy_ma50).astype(float).fillna(0.5)

        cov60 = work["log_ret_1"].rolling(60, min_periods=30).cov(work["spy_ret_1"])
        var60 = work["spy_ret_1"].rolling(60, min_periods=30).var()
        beta60 = (cov60 / (var60 + 1e-8)).fillna(1.0).clip(-2.0, 4.0)
        work["beta_60"] = beta60
        work["excess_mom_20"] = (work["log_ret_20"] - beta60 * work["spy_ret_20"]).clip(-1.5, 1.5)
    else:
        work["spy_ret_1"] = 0.0
        work["spy_ret_5"] = 0.0
        work["spy_ret_20"] = 0.0
        work["rel_ret_1"] = work["log_ret_1"].clip(-0.5, 0.5)
        work["rel_ret_5"] = work["log_ret_5"].clip(-0.8, 0.8)
        work["rel_ret_20"] = work["log_ret_20"].clip(-1.5, 1.5)
        work["spy_above_ma50"] = 0.5
        work["beta_60"] = 1.0
        work["excess_mom_20"] = work["log_ret_20"].clip(-1.5, 1.5)

    if vix_avail:
        vix_c = vix_aligned["vix_close"].ffill().clip(lower=5.0, upper=150.0)
        work["vix_level"] = (vix_c / 100.0).fillna(0.20)
        work["vix_chg_5"] = (vix_c / vix_c.shift(5).clip(lower=5.0) - 1.0).fillna(0.0).clip(-1.0, 2.0)
        vix_ma60 = vix_c.rolling(60, min_periods=20).mean()
        vix_std60 = vix_c.rolling(60, min_periods=20).std()
        work["vix_z_60"] = (
            (vix_c - vix_ma60) / (vix_std60.replace(0.0, np.nan) + 1e-4)
        ).fillna(0.0).clip(-4.0, 4.0)
    else:
        work["vix_level"] = 0.20
        work["vix_chg_5"] = 0.0
        work["vix_z_60"] = 0.0

    # Replace infinities cleanly without backfilling future information
    for col in MODEL_FEATURES:
        work[col] = pd.to_numeric(work[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

    return work


def extract_model_rows(df_feat: pd.DataFrame) -> pd.DataFrame:
    """Return strictly valid post-warmup rows with finite MODEL_FEATURES."""
    if df_feat is None or df_feat.empty:
        return pd.DataFrame()
    return df_feat.dropna(subset=MODEL_FEATURES).reset_index(drop=True)
