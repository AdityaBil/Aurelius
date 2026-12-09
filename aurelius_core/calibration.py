"""Out-of-sample probability calibration, 3-state decision policy, and sentiment fusion."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score


def _clip_probs(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip_probs(p, 1e-6)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zc))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) with uniform probability bins."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = _clip_probs(y_prob, 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(yt[mask].mean()) - float(yp[mask].mean()))
    return float(ece)


def calibration_bins_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    edges: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Return empirical hit-rate breakdown across probability/confidence bins."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = _clip_probs(y_prob, 1e-6)
    if edges is None:
        edges = [0.0, 0.42, 0.46, 0.50, 0.54, 0.58, 0.65, 1.0]
    rows: list[dict[str, Any]] = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (yp >= lo) & (yp <= hi if i == len(edges) - 2 else yp < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        rows.append(
            {
                "bin": f"[{lo:.2f}, {hi:.2f})",
                "count": cnt,
                "mean_pred": round(float(yp[mask].mean()), 4),
                "empirical_up_rate": round(float(yt[mask].mean()), 4),
                "abs_gap": round(abs(float(yt[mask].mean()) - float(yp[mask].mean())), 4),
            }
        )
    return rows


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Compute core discrimination and calibration metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp = _clip_probs(y_prob, 1e-6)
    preds = (yp >= threshold).astype(int)
    auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.5
    return {
        "roc_auc": round(auc, 5),
        "log_loss": round(float(log_loss(yt, yp, labels=[0, 1])), 5),
        "brier_score": round(float(brier_score_loss(yt, yp)), 5),
        "ece": round(expected_calibration_error(yt, yp, n_bins=10), 5),
        "accuracy": round(float(accuracy_score(yt, preds)), 5),
        "balanced_accuracy": round(float(balanced_accuracy_score(yt, preds)), 5),
        "base_rate": round(float(yt.mean()), 5),
        "mean_pred": round(float(yp.mean()), 5),
    }


def fit_temperature_logit_calibrator(y_true: np.ndarray, y_prob: np.ndarray, l2: float = 5e-2) -> dict[str, Any]:
    """Fit 1-parameter temperature scaling on logits: sigmoid(a * logit(p)).

    Preserves the 0.50 decision boundary and full ROC-AUC while correcting tail over/under-confidence
    without overfitting intercept shifts to single-year market drift.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    z = _logit(y_prob)

    def obj(params: np.ndarray) -> float:
        a = float(params[0])
        p = _clip_probs(_sigmoid(a * z), 1e-6)
        nll = -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        reg = l2 * ((a - 1.0) ** 2)
        return float(nll + reg)

    res = minimize(obj, x0=np.array([1.0]), bounds=[(0.15, 3.0)], method="L-BFGS-B")
    return {"method": "temperature_logit", "a": round(float(res.x[0]), 6), "b": 0.0}


def fit_platt_logit_calibrator(y_true: np.ndarray, y_prob: np.ndarray, l2: float = 5e-2) -> dict[str, Any]:
    """Fit regularized Platt scaling on logits: sigmoid(a * logit(p) + b)."""
    yt = np.asarray(y_true, dtype=np.float64)
    z = _logit(y_prob)

    def obj(params: np.ndarray) -> float:
        a, b = params
        p = _clip_probs(_sigmoid(a * z + b), 1e-6)
        nll = -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        reg = l2 * ((a - 1.0) ** 2 + b ** 2)
        return float(nll + reg)

    res = minimize(obj, x0=np.array([1.0, 0.0]), bounds=[(0.15, 3.0), (-1.5, 1.5)], method="L-BFGS-B")
    a, b = float(res.x[0]), float(res.x[1])
    return {"method": "platt_logit", "a": round(a, 6), "b": round(b, 6)}


def fit_isotonic_calibrator(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    """Fit Isotonic Regression and export portable piecewise-linear knot arrays."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = _clip_probs(y_prob, 1e-6)
    iso = IsotonicRegression(y_min=0.05, y_max=0.95, out_of_bounds="clip")
    iso.fit(yp, yt)
    return {
        "method": "isotonic",
        "x_thresholds": [round(float(x), 6) for x in iso.X_thresholds_],
        "y_thresholds": [round(float(y), 6) for y in iso.y_thresholds_],
    }


def apply_calibrator(calibrator: dict[str, Any], y_prob: np.ndarray | float) -> np.ndarray:
    """Apply JSON-serialized calibrator without sklearn pickle dependencies."""
    arr = np.atleast_1d(np.asarray(y_prob, dtype=np.float64))
    method = (calibrator or {}).get("method", "identity")
    if method in ("platt_logit", "temperature_logit"):
        a = float(calibrator.get("a", 1.0))
        b = float(calibrator.get("b", 0.0))
        out = _sigmoid(a * _logit(arr) + b)
        return np.clip(out, 0.02, 0.98)
    if method == "isotonic":
        xs = np.asarray(calibrator.get("x_thresholds", [0.0, 1.0]), dtype=np.float64)
        ys = np.asarray(calibrator.get("y_thresholds", [0.0, 1.0]), dtype=np.float64)
        out = np.interp(arr, xs, ys)
        return np.clip(out, 0.02, 0.98)
    return np.clip(arr, 0.02, 0.98)


def select_best_calibrator(y_cal: np.ndarray, p_cal_raw: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select smooth monotonic calibrator via chronological CV inside the calibration fold."""
    yt = np.asarray(y_cal, dtype=int)
    yp = _clip_probs(p_cal_raw, 1e-6)
    n = len(yt)
    n_folds = 3
    fold_size = n // n_folds

    candidates = ["identity", "temperature_logit", "platt_logit"]
    oof_scores: dict[str, list[float]] = {m: [] for m in candidates}

    # Chronological leave-one-block-out within calibration set
    for k in range(n_folds):
        val_start = k * fold_size
        val_end = (k + 1) * fold_size if k < n_folds - 1 else n
        val_mask = np.zeros(n, dtype=bool)
        val_mask[val_start:val_end] = True
        tr_mask = ~val_mask
        if len(np.unique(yt[tr_mask])) < 2 or val_mask.sum() < 50:
            continue

        for m in candidates:
            if m == "identity":
                cal = {"method": "identity"}
            elif m == "temperature_logit":
                cal = fit_temperature_logit_calibrator(yt[tr_mask], yp[tr_mask])
            else:
                cal = fit_platt_logit_calibrator(yt[tr_mask], yp[tr_mask])
            pred = apply_calibrator(cal, yp[val_mask])
            ll = log_loss(yt[val_mask], pred, labels=[0, 1])
            ece = expected_calibration_error(yt[val_mask], pred)
            oof_scores[m].append(ll + 0.5 * ece)

    summary = {
        m: round(float(np.mean(vals)), 6) if vals else 999.0
        for m, vals in oof_scores.items()
    }
    best_method = min(summary, key=lambda m: summary[m])

    # Refit chosen calibrator on full calibration period
    if best_method == "temperature_logit":
        final_cal = fit_temperature_logit_calibrator(yt, yp)
    elif best_method == "platt_logit":
        final_cal = fit_platt_logit_calibrator(yt, yp)
    else:
        final_cal = {"method": "identity"}

    return final_cal, {"cv_scores": summary, "selected": best_method}


def select_decision_band(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    *,
    min_up_coverage: float = 0.22,
    min_neutral_coverage: float = 0.25,
) -> dict[str, Any]:
    """Select calibrated 3-state (DOWN / NEUTRAL / UP) decision band on calibration fold.

    Ensures:
    - DOWN never triggers when calibrated P(UP) >= 0.50 (lower_threshold <= 0.495).
    - UP requires calibrated edge above both 0.50 and passive drift (~0.55-0.575).
    - NEUTRAL covers the uncertain / low-edge drift region honestly.
    """
    yt = np.asarray(y_cal, dtype=int)
    yp = np.asarray(p_cal, dtype=np.float64)
    base_rate = float(yt.mean())

    best_lo = 0.495
    for lo_cand in (0.485, 0.490, 0.495):
        dn_mask = yp <= lo_cand
        if dn_mask.sum() >= 30 and (1.0 - float(yt[dn_mask].mean())) > 0.50:
            best_lo = lo_cand
            break

    best_cfg: dict[str, Any] | None = None
    best_score = -1e9
    hi_grid = np.round(np.arange(0.545, 0.580, 0.005), 4)

    for hi in hi_grid:
        up_mask = yp >= hi
        dn_mask = yp <= best_lo
        neu_mask = (~up_mask) & (~dn_mask)
        up_cov = float(up_mask.mean())
        neu_cov = float(neu_mask.mean())
        if up_cov < min_up_coverage or neu_cov < min_neutral_coverage:
            continue

        up_prec = float(yt[up_mask].mean())
        lift_up = up_prec - base_rate
        score = lift_up * math.sqrt(up_cov)
        if score > best_score:
            best_score = score
            dir_mask = up_mask | dn_mask
            dir_acc = float(((yp[dir_mask] >= 0.5).astype(int) == yt[dir_mask]).mean()) if dir_mask.any() else base_rate
            best_cfg = {
                "lower_threshold": float(best_lo),
                "upper_threshold": float(hi),
                "base_rate_cal": round(base_rate, 4),
                "cal_directional_accuracy": round(dir_acc, 4),
                "cal_up_precision": round(up_prec, 4),
                "cal_up_coverage": round(up_cov, 4),
                "cal_neutral_coverage": round(neu_cov, 4),
            }

    if best_cfg is None:
        fallback_hi = round(max(0.555, min(0.575, float(np.quantile(yp, 0.65)))), 4)
        best_cfg = {
            "lower_threshold": float(best_lo),
            "upper_threshold": float(fallback_hi),
            "base_rate_cal": round(base_rate, 4),
            "cal_directional_accuracy": None,
            "cal_up_coverage": None,
        }
    return best_cfg


def fuse_technical_and_sentiment(
    p_tech: float,
    effective_sentiment: float,
    *,
    max_log_odds_shift: float = 0.25,
) -> dict[str, Any]:
    """Combine calibrated technical probability with FinBERT sentiment via bounded log-odds."""
    p_t = float(np.clip(p_tech, 0.02, 0.98))
    eff_s = float(np.clip(effective_sentiment, -1.0, 1.0))

    logit_t = math.log(p_t / (1.0 - p_t))
    delta_logit = float(np.clip(max_log_odds_shift * eff_s, -max_log_odds_shift, max_log_odds_shift))
    p_final = float(1.0 / (1.0 + math.exp(-np.clip(logit_t + delta_logit, -20.0, 20.0))))
    p_final = float(np.clip(p_final, 0.02, 0.98))

    signal_conflict = bool(
        (p_t >= 0.53 and eff_s <= -0.25) or (p_t <= 0.47 and eff_s >= 0.25)
    )
    return {
        "technical_probability_up": round(p_t, 4),
        "final_probability_up": round(p_final, 4),
        "sentiment_probability_delta": round(p_final - p_t, 4),
        "signal_conflict": signal_conflict,
    }


def apply_decision_policy(
    prob_up: float,
    *,
    lower_threshold: float = 0.475,
    upper_threshold: float = 0.525,
    signal_conflict: bool = False,
    vol_ratio_5_20: float | None = None,
    vix_level: float | None = None,
) -> dict[str, Any]:
    """Map calibrated probability & market uncertainty context into UP / NEUTRAL / DOWN."""
    p = float(np.clip(prob_up, 0.0, 1.0))

    # Widen the neutral abstention band slightly under extreme volatility spikes or conflicting signals
    extra_margin = 0.0
    uncertainty_reasons: list[str] = []
    if signal_conflict:
        extra_margin += 0.015
        uncertainty_reasons.append("Conflicting technical trend and news sentiment")
    if vix_level is not None and vix_level >= 0.35:
        extra_margin += 0.01
        uncertainty_reasons.append("Elevated market volatility regime (VIX >= 35)")
    elif vol_ratio_5_20 is not None and vol_ratio_5_20 >= 2.2:
        extra_margin += 0.01
        uncertainty_reasons.append("Short-term volatility spike vs 20D baseline")

    eff_lo = max(0.35, lower_threshold - extra_margin)
    eff_hi = min(0.65, upper_threshold + extra_margin)

    if p >= eff_hi:
        signal = "UP"
        confidence_pct = p * 100.0
    elif p <= eff_lo:
        signal = "DOWN"
        confidence_pct = (1.0 - p) * 100.0
    else:
        signal = "NEUTRAL"
        confidence_pct = max(p, 1.0 - p) * 100.0
        if not uncertainty_reasons:
            uncertainty_reasons.append(
                f"Calibrated probability ({p * 100:.1f}%) lies inside neutral low-edge band "
                f"[{eff_lo * 100:.1f}%, {eff_hi * 100:.1f}%]"
            )

    edge = abs(p - 0.50)
    if signal == "NEUTRAL":
        conviction_tier = "LOW"
    elif edge >= 0.08 and not uncertainty_reasons:
        conviction_tier = "HIGH"
    else:
        conviction_tier = "MODERATE"

    return {
        "signal": signal,
        "confidence": round(confidence_pct, 2),
        "conviction_tier": conviction_tier,
        "effective_lower_threshold": round(eff_lo, 4),
        "effective_upper_threshold": round(eff_hi, 4),
        "uncertainty_reasons": uncertainty_reasons,
    }
