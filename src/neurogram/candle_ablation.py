"""Causal candle-structure feature ablation for GRAMUSDT paper research.

Compares the existing compact feature set with a predeclared OHLC/volume
extension using one fixed LogisticRegression configuration and identical
chronological folds. No tuning, holdout access, deployment, or live orders.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from .features import build_features
from .label_study import (
    HORIZON_BARS,
    PROBABILITY_THRESHOLD,
    ROUND_TRIP_COST,
    _build_baseline_labels,
    _folds,
    _paper_metrics,
)


def _frame_sha256(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()


def _make_feature_sets(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build base and extended features using only information known at candle close."""
    base = build_features(frame).copy()
    volume = pd.to_numeric(frame["volume"], errors="coerce")
    base["volume_change"] = np.log1p(volume).diff()

    open_ = pd.to_numeric(frame["open"], errors="coerce")
    high = pd.to_numeric(frame["high"], errors="coerce")
    low = pd.to_numeric(frame["low"], errors="coerce")
    close = pd.to_numeric(frame["close"], errors="coerce")
    candle_range = (high - low).clip(lower=0)
    safe_range = candle_range.replace(0, np.nan)

    extended = base.copy()
    extended["candle_body_pct"] = close / open_ - 1.0
    extended["candle_range_pct"] = candle_range / close
    extended["candle_close_location"] = ((close - low) / safe_range).fillna(0.5)
    extended["upper_wick_pct"] = (high - pd.concat([open_, close], axis=1).max(axis=1)) / close
    extended["lower_wick_pct"] = (pd.concat([open_, close], axis=1).min(axis=1) - low) / close

    log_volume = np.log1p(volume)
    rolling_mean = log_volume.rolling(96, min_periods=96).mean()
    rolling_std = log_volume.rolling(96, min_periods=96).std(ddof=0).replace(0, np.nan)
    extended["volume_zscore_96"] = (log_volume - rolling_mean) / rolling_std

    base = base.replace([np.inf, -np.inf], np.nan)
    extended = extended.replace([np.inf, -np.inf], np.nan)
    return base, extended


def _fit_and_score(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    folds: list[dict],
) -> dict:
    x = features.to_numpy(dtype=np.float64)
    y = labels["label"].to_numpy(dtype=float)
    gross = labels["gross_return"].to_numpy(dtype=float)
    valid = features.notna().all(axis=1).to_numpy() & np.isfinite(y)
    fold_results = []

    for fold in folds:
        train_idx = fold["train_idx"]
        validation_idx = fold["validation_idx"]
        train_idx = train_idx[valid[train_idx]]
        validation_idx = validation_idx[valid[validation_idx]]
        if len(train_idx) < 500 or len(validation_idx) < 100:
            raise ValueError(f"fold {fold['fold']} has insufficient valid rows")

        scaler = StandardScaler().fit(x[train_idx])
        x_train = scaler.transform(x[train_idx])
        x_validation = scaler.transform(x[validation_idx])
        model = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
        model.fit(x_train, y[train_idx].astype(int))

        raw = model.predict_proba(x_validation)
        probabilities = np.zeros((len(validation_idx), 3), dtype=float)
        classes = [int(value) for value in model.classes_]
        for column, label in enumerate((-1, 0, 1)):
            if label in classes:
                probabilities[:, column] = raw[:, classes.index(label)]
        totals = probabilities.sum(axis=1, keepdims=True)
        if not np.isfinite(probabilities).all() or (totals <= 0).any():
            raise ValueError("model produced invalid class probabilities")
        probabilities /= totals

        y_validation = y[validation_idx].astype(int)
        predicted = np.asarray((-1, 0, 1))[probabilities.argmax(axis=1)]
        one_hot = np.eye(3, dtype=float)[y_validation + 1]
        finite_rewards = gross[train_idx][np.isfinite(gross[train_idx])]
        if len(finite_rewards) < 100:
            raise ValueError("training fold has insufficient reward observations")
        reward_scale = float(np.median(np.abs(finite_rewards)))
        if not np.isfinite(reward_scale) or reward_scale <= 0:
            raise ValueError("training fold reward scale is invalid")

        fold_results.append({
            "fold": fold["fold"],
            "training_rows": int(len(train_idx)),
            "validation_rows": int(len(validation_idx)),
            "class_distribution": {
                str(label): float(np.mean(y_validation == label)) for label in (-1, 0, 1)
            },
            "accuracy": float(np.mean(predicted == y_validation)),
            "log_loss": float(log_loss(
                y_validation, probabilities, labels=[-1, 0, 1]
            )),
            "multiclass_brier": float(np.mean(np.sum(
                (probabilities - one_hot) ** 2, axis=1
            ))),
            "paper": _paper_metrics(
                validation_idx,
                probabilities,
                reward_scale,
                PROBABILITY_THRESHOLD,
                False,
                gross,
            ),
        })

    returns = [item["paper"]["net_return"] for item in fold_results]
    factors = [item["paper"]["profit_factor"] for item in fold_results]
    return {
        "fold_count": len(fold_results),
        "folds": fold_results,
        "median_net_return": float(np.median(returns)),
        "median_profit_factor": float(np.median(factors)),
        "total_trades": int(sum(item["paper"]["trades"] for item in fold_results)),
        "positive_folds": int(sum(value > 0 for value in returns)),
    }


def run_candle_structure_ablation(
    data_path: str,
    output_dir: str = "artifacts/candle-structure-ablation",
) -> dict:
    """Compare base features with a fixed candle-anatomy/volume extension."""
    path = Path(data_path)
    if not path.is_file():
        raise ValueError("GRAMUSDT candle CSV does not exist")
    source = pd.read_csv(path, parse_dates=["open_time"])
    required = {"open_time", "open", "high", "low", "close", "volume"}
    if not required.issubset(source.columns):
        raise ValueError(f"candle CSV missing columns: {sorted(required - set(source.columns))}")
    if len(source) < 3000:
        raise ValueError("ablation requires at least 3,000 GRAMUSDT 15m candles")

    total_rows = len(source)
    cutoff = int(total_rows * 0.70)
    frame = source.iloc[:cutoff].copy().reset_index(drop=True)
    del source
    if not frame["open_time"].is_monotonic_increasing or frame["open_time"].duplicated().any():
        raise ValueError("pre-holdout candles must be strictly chronological without duplicates")
    delta = pd.to_datetime(frame["open_time"], utc=True).diff().dropna()
    if not (delta == pd.Timedelta(minutes=15)).all():
        raise ValueError("pre-holdout GRAMUSDT candles must be contiguous 15m bars")

    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    open_values, high_values, low_values, close_values, volume_values = (
        frame[name].to_numpy(dtype=float)
        for name in ("open", "high", "low", "close", "volume")
    )
    if not all(np.isfinite(values).all() for values in (
        open_values, high_values, low_values, close_values, volume_values
    )):
        raise ValueError("OHLCV values must be finite")
    if (
        (open_values <= 0).any()
        or (high_values <= 0).any()
        or (low_values <= 0).any()
        or (close_values <= 0).any()
        or (volume_values < 0).any()
    ):
        raise ValueError("prices must be positive and volume non-negative")
    if (
        (high_values < low_values).any()
        or (high_values < np.maximum(open_values, close_values)).any()
        or (low_values > np.minimum(open_values, close_values)).any()
    ):
        raise ValueError("OHLC candle ranges are inconsistent")

    base, extended = _make_feature_sets(frame)
    labels = _build_baseline_labels(frame, HORIZON_BARS)
    folds = _folds(len(frame), len(frame), HORIZON_BARS)
    if len(folds) != 3:
        raise ValueError("could not construct three chronological purged folds")

    results = {
        "base_features": _fit_and_score(base, labels, folds),
        "base_plus_candle_structure": _fit_and_score(extended, labels, folds),
    }
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    report = {
        "symbol": "GRAMUSDT",
        "interval": "15m",
        "source": "OKX",
        "study": "fixed_logistic_candle_structure_feature_ablation",
        "data": {
            "total_source_rows": total_rows,
            "pre_holdout_rows_before_feature_engineering": cutoff,
            "excluded_validation_and_retired_holdout_rows": total_rows - cutoff,
            "pre_holdout_data_sha256": _frame_sha256(frame),
        },
        "protocol": {
            "folds": 3,
            "chronological": True,
            "purge_bars": HORIZON_BARS,
            "horizon_bars": HORIZON_BARS,
            "round_trip_cost_fraction": ROUND_TRIP_COST,
            "fixed_probability_threshold": PROBABILITY_THRESHOLD,
            "model": "LogisticRegression C=0.1 with fold-local StandardScaler",
            "feature_sets": {
                "base": list(base.columns),
                "extended_only": list(extended.columns[len(base.columns):]),
            },
            "extended_features_are_causal_at_candle_close": True,
            "rolling_volume_window_bars": 96,
            "hyperparameter_tuning": False,
            "threshold_tuning": False,
            "retired_holdout_access": False,
        },
        "results": results,
        "safety": {
            "paper_only": True,
            "real_orders_enabled": False,
            "forecast_creation_enabled": False,
            "champion_activated": False,
            "production_model_modified": False,
        },
    }
    report_path = root / "candle_structure_ablation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest = {
        "symbol": "GRAMUSDT",
        "interval": "15m",
        "pre_holdout_data_sha256": report["data"]["pre_holdout_data_sha256"],
        "holdout_accessed": False,
        "paper_only": True,
        "real_orders_enabled": False,
        "champion_activated": False,
    }
    (root / "study_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return report
