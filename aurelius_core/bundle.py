"""Atomic, hash-verified model bundle persistence and fail-closed runtime loading."""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import joblib
import numpy as np

from aurelius_core.features import FEATURE_SCHEMA_VERSION, HUMAN_FEATURE_LABELS, MODEL_FEATURES
from aurelius_core.modeling import (
    RobustScalerParams,
    predict_lightgbm_booster,
    predict_logistic_model,
    predict_xgboost_booster,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compute_bundle_hash(payload_meta: dict[str, Any], artifact_paths: list[str]) -> str:
    h = hashlib.sha256()
    canonical = json.dumps(payload_meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    h.update(canonical)
    for path in sorted(artifact_paths):
        if path and os.path.isfile(path):
            h.update(os.path.basename(path).encode("utf-8"))
            with open(path, "rb") as fh:
                while chunk := fh.read(65536):
                    h.update(chunk)
    return h.hexdigest()


def save_model_bundle(
    base_dir: str,
    *,
    config_meta: dict[str, Any],
    scaler_params: RobustScalerParams,
    calibrator: dict[str, Any],
    decision_thresholds: dict[str, Any],
    ensemble_weights: dict[str, float],
    logistic_model: dict[str, Any] | None = None,
    lgbm_booster: Any | None = None,
    xgb_booster: Any | None = None,
    keras_model: Any | None = None,
) -> dict[str, Any]:
    """Atomically write all bundle artifacts and embed cryptographic bundle SHA256."""
    artifact_files: list[str] = []

    # Always write scaler.pkl (backward compat) AND JSON scaler_params (version-independent)
    from sklearn.preprocessing import RobustScaler

    sk_scaler = RobustScaler()
    sk_scaler.center_ = np.asarray(scaler_params.center, dtype=np.float64)
    sk_scaler.scale_ = np.asarray(scaler_params.scale, dtype=np.float64)
    sk_scaler.n_features_in_ = len(scaler_params.feature_names)
    sk_scaler.feature_names_in_ = np.asarray(scaler_params.feature_names, dtype=object)
    joblib.dump(sk_scaler, os.path.join(base_dir, "scaler.pkl"))

    if lgbm_booster is not None and ensemble_weights.get("lgbm", 0.0) > 0:
        lgbm_path = os.path.join(base_dir, "lgbm_model.txt")
        lgbm_booster.save_model(lgbm_path)
        artifact_files.append(lgbm_path)

    if xgb_booster is not None and ensemble_weights.get("xgb", 0.0) > 0:
        xgb_path = os.path.join(base_dir, "xgb_model.json")
        xgb_booster.save_model(xgb_path)
        artifact_files.append(xgb_path)

    if keras_model is not None and ensemble_weights.get("transformer", 0.0) > 0:
        keras_path = os.path.join(base_dir, "stock_model.keras")
        keras_model.save(keras_path)
        artifact_files.append(keras_path)

    hash_core = {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "features": list(scaler_params.feature_names),
        "lookback": int(config_meta["lookback"]),
        "forward_days": int(config_meta["forward_days"]),
        "scaler_params": scaler_params.to_dict(),
        "calibrator": calibrator,
        "decision_thresholds": decision_thresholds,
        "ensemble_weights": ensemble_weights,
        "logistic_model": logistic_model if ensemble_weights.get("logistic", 0.0) > 0 else None,
    }
    bundle_sha = _compute_bundle_hash(hash_core, artifact_files)

    full_config = {
        **config_meta,
        "schema_version": FEATURE_SCHEMA_VERSION,
        "bundle_sha256": bundle_sha,
        "artifacts": [os.path.basename(p) for p in artifact_files],
        "scaler_params": scaler_params.to_dict(),
        "calibrator": calibrator,
        "decision_thresholds": decision_thresholds,
        "best_threshold": float(decision_thresholds.get("upper_threshold", 0.525)),
        "ensemble_weights": ensemble_weights,
        "logistic_model": logistic_model if ensemble_weights.get("logistic", 0.0) > 0 else None,
    }

    cfg_path = os.path.join(base_dir, "model_config.json")
    tmp_path = cfg_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(full_config, fh, indent=2)
    os.replace(tmp_path, cfg_path)
    return full_config


class LoadedBundle:
    """Verified runtime predictor wrapping ensemble components + calibrator."""

    def __init__(
        self,
        *,
        config: dict[str, Any],
        scaler: RobustScalerParams,
        calibrator: dict[str, Any],
        thresholds: dict[str, Any],
        ensemble_weights: dict[str, float],
        logistic_model: dict[str, Any] | None,
        lgbm_booster: Any | None,
        xgb_booster: Any | None,
        keras_model: Any | None,
        verified: bool,
        verification_error: str | None = None,
    ):
        self.config = config
        self.scaler = scaler
        self.calibrator = calibrator
        self.thresholds = thresholds
        self.ensemble_weights = ensemble_weights
        self.logistic_model = logistic_model
        self.lgbm_booster = lgbm_booster
        self.xgb_booster = xgb_booster
        self.keras_model = keras_model
        self.verified = verified
        self.verification_error = verification_error

    @property
    def lookback(self) -> int:
        return int(self.config.get("lookback", 20))

    @property
    def features(self) -> list[str]:
        return list(self.config.get("features", MODEL_FEATURES))

    def predict_raw_components(self, feat_matrix: np.ndarray) -> dict[str, float]:
        """Compute individual uncalibrated P(UP) component probabilities from (T, F) matrix."""
        if len(feat_matrix) < self.lookback:
            raise ValueError(f"Need at least {self.lookback} valid feature rows, got {len(feat_matrix)}")

        scaled_seq = self.scaler.transform(feat_matrix[-self.lookback:])
        latest_raw = feat_matrix[-1:, :]
        latest_scaled = scaled_seq[-1:, :]

        preds: dict[str, float] = {}
        if self.ensemble_weights.get("lgbm", 0.0) > 0 and self.lgbm_booster is not None:
            preds["lgbm"] = float(predict_lightgbm_booster(self.lgbm_booster, latest_raw)[0])
        if self.ensemble_weights.get("xgb", 0.0) > 0 and self.xgb_booster is not None:
            preds["xgb"] = float(predict_xgboost_booster(self.xgb_booster, latest_raw)[0])
        if self.ensemble_weights.get("logistic", 0.0) > 0 and self.logistic_model is not None:
            preds["logistic"] = float(predict_logistic_model(self.logistic_model, latest_scaled)[0])
        if self.ensemble_weights.get("transformer", 0.0) > 0 and self.keras_model is not None:
            seq_in = scaled_seq.reshape(1, self.lookback, len(self.features))
            preds["transformer"] = float(self.keras_model.predict(seq_in, verbose=0)[0][0])
        return preds

    def predict_technical_probability(self, feat_matrix: np.ndarray) -> dict[str, Any]:
        """Return raw blended score + calibrated out-of-sample technical probability."""
        comps = self.predict_raw_components(feat_matrix)
        num = 0.0
        den = 0.0
        for name, val in comps.items():
            w = float(self.ensemble_weights.get(name, 0.0))
            if w > 0:
                num += w * val
                den += w
        if den <= 0:
            raise RuntimeError("No active ensemble components available for inference")

        raw_prob = float(np.clip(num / den, 1e-5, 1.0 - 1e-5))
        from aurelius_core.calibration import apply_calibrator

        cal_prob = float(apply_calibrator(self.calibrator, raw_prob)[0])
        return {
            "raw_probability_up": round(raw_prob, 4),
            "calibrated_probability_up": round(cal_prob, 4),
            "raw_model_score": round(raw_prob * 100.0, 2),
            "component_probabilities": {k: round(v, 4) for k, v in comps.items()},
        }

    def explain_prediction(self, feat_matrix: np.ndarray, top_k: int = 6) -> list[dict[str, Any]]:
        """Compute genuine per-prediction feature attributions (TreeSHAP + linear log-odds)."""
        scaled_latest = self.scaler.transform(feat_matrix[-1:, :])[0]
        latest_raw = feat_matrix[-1:, :]
        n_feat = len(self.features)
        agg_contrib = np.zeros(n_feat, dtype=np.float64)
        total_w = 0.0

        w_lgb = float(self.ensemble_weights.get("lgbm", 0.0))
        if w_lgb > 0 and self.lgbm_booster is not None:
            try:
                shap_vals = np.asarray(self.lgbm_booster.predict(latest_raw, pred_contrib=True))[0, :n_feat]
                agg_contrib += w_lgb * shap_vals
                total_w += w_lgb
            except Exception:
                pass

        w_xgb = float(self.ensemble_weights.get("xgb", 0.0))
        if w_xgb > 0 and self.xgb_booster is not None:
            try:
                import xgboost as xgb

                shap_vals = np.asarray(
                    self.xgb_booster.predict(xgb.DMatrix(latest_raw), pred_contribs=True)
                )[0, :n_feat]
                agg_contrib += w_xgb * shap_vals
                total_w += w_xgb
            except Exception:
                pass

        w_log = float(self.ensemble_weights.get("logistic", 0.0))
        if w_log > 0 and self.logistic_model is not None:
            coef = np.asarray(self.logistic_model["coef"], dtype=np.float64)
            agg_contrib += w_log * (coef * scaled_latest)
            total_w += w_log

        if total_w > 0:
            agg_contrib /= total_w
        else:
            # Fallback to global trained feature importances weighted by signed scaled deviation
            global_imp = self.config.get("feature_importances", [])
            imp_map = {item["feature"]: float(item["importance"]) for item in global_imp}
            for idx, fname in enumerate(self.features):
                agg_contrib[idx] = imp_map.get(fname, 0.0) * float(scaled_latest[idx])

        abs_sum = float(np.sum(np.abs(agg_contrib))) + 1e-9
        ranked_idx = np.argsort(-np.abs(agg_contrib))[:top_k]
        drivers: list[dict[str, Any]] = []
        for idx in ranked_idx:
            fname = self.features[int(idx)]
            contrib = float(agg_contrib[int(idx)])
            drivers.append(
                {
                    "feature": fname,
                    "label": HUMAN_FEATURE_LABELS.get(fname, fname),
                    "value": round(float(latest_raw[0, int(idx)]), 4),
                    "log_odds_contribution": round(contrib, 5),
                    "share_pct": round(abs(contrib) / abs_sum * 100.0, 1),
                    "direction": "bullish" if contrib >= 0 else "bearish",
                }
            )
        return drivers


def load_and_verify_bundle(base_dir: str) -> LoadedBundle | None:
    """Load and cryptographically verify atomic model bundle. Fails closed on mismatch."""
    cfg_path = os.path.join(base_dir, "model_config.json")
    if not os.path.isfile(cfg_path):
        print("  [WARN] model_config.json missing; bundle unavailable")
        return None

    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    if cfg.get("schema_version") != FEATURE_SCHEMA_VERSION:
        print(
            f"  [WARN] Schema version mismatch: config={cfg.get('schema_version')} "
            f"vs runtime={FEATURE_SCHEMA_VERSION}. Failing closed."
        )
        return None

    features = cfg.get("features", [])
    if list(features) != list(MODEL_FEATURES):
        print("  [WARN] Feature list mismatch against MODEL_FEATURES. Failing closed.")
        return None

    scaler_dict = cfg.get("scaler_params")
    calibrator = cfg.get("calibrator")
    thresholds = cfg.get("decision_thresholds")
    ensemble_weights = cfg.get("ensemble_weights") or {}
    expected_sha = cfg.get("bundle_sha256")
    if not all([scaler_dict, calibrator, thresholds, ensemble_weights, expected_sha]):
        print("  [WARN] Incomplete bundle metadata in model_config.json. Failing closed.")
        return None

    scaler = RobustScalerParams.from_dict(scaler_dict)
    if len(scaler.center) != len(MODEL_FEATURES) or scaler.feature_names != list(MODEL_FEATURES):
        print("  [WARN] Scaler feature dimensionality mismatch. Failing closed.")
        return None

    # Verify cryptographic hash over config core + disk artifacts
    artifact_names = cfg.get("artifacts", [])
    artifact_paths = [os.path.join(base_dir, name) for name in artifact_names]
    for path in artifact_paths:
        if not os.path.isfile(path):
            print(f"  [WARN] Missing bundle artifact {os.path.basename(path)}. Failing closed.")
            return None

    hash_core = {
        "schema_version": cfg["schema_version"],
        "features": list(scaler.feature_names),
        "lookback": int(cfg["lookback"]),
        "forward_days": int(cfg["forward_days"]),
        "scaler_params": scaler.to_dict(),
        "calibrator": calibrator,
        "decision_thresholds": thresholds,
        "ensemble_weights": ensemble_weights,
        "logistic_model": cfg.get("logistic_model") if ensemble_weights.get("logistic", 0.0) > 0 else None,
    }
    actual_sha = _compute_bundle_hash(hash_core, artifact_paths)
    if actual_sha != expected_sha:
        print(f"  [WARN] Bundle SHA256 mismatch ({actual_sha[:12]} != {expected_sha[:12]}). Failing closed.")
        return None

    lgbm_booster = None
    xgb_booster = None
    keras_model = None
    logistic_model = cfg.get("logistic_model")

    if ensemble_weights.get("lgbm", 0.0) > 0:
        import lightgbm as lgb

        lgbm_booster = lgb.Booster(model_file=os.path.join(base_dir, "lgbm_model.txt"))

    if ensemble_weights.get("xgb", 0.0) > 0:
        import xgboost as xgb

        xgb_booster = xgb.Booster()
        xgb_booster.load_model(os.path.join(base_dir, "xgb_model.json"))

    if ensemble_weights.get("transformer", 0.0) > 0:
        from tensorflow import keras

        keras_path = os.path.join(base_dir, "stock_model.keras")
        keras_model = keras.models.load_model(keras_path, compile=False)
        if tuple(keras_model.input_shape[1:]) != (int(cfg["lookback"]), len(MODEL_FEATURES)):
            print("  [WARN] Keras model input shape mismatch. Failing closed.")
            return None

    print(
        f"  [OK] Verified bundle {cfg.get('bundle_version', '3.0')} "
        f"(sha={actual_sha[:10]}, active={list(ensemble_weights.keys())}, "
        f"lookback={cfg['lookback']}, features={len(MODEL_FEATURES)})"
    )
    return LoadedBundle(
        config=cfg,
        scaler=scaler,
        calibrator=calibrator,
        thresholds=thresholds,
        ensemble_weights=ensemble_weights,
        logistic_model=logistic_model,
        lgbm_booster=lgbm_booster,
        xgb_booster=xgb_booster,
        keras_model=keras_model,
        verified=True,
    )
