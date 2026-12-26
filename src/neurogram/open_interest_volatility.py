"""Prospective-style, pre-holdout OI feature ablation for GRAMUSDT 15m volatility.

Input is an offline, timestamp-aligned export of OKX candles and finalized OI
observations. The study predicts next-four-bar realized volatility, not price
direction. It never trains on the retired final 30% of the source file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import build_features

HORIZON_BARS = 4
MIN_SOURCE_ROWS = 3000
OI_COLUMNS = ("open_interest_contracts", "open_interest_base", "open_interest_usd")


def _sha256(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()


def _oi_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Only current/past OI values; no forward fill across missing samples."""
    out = pd.DataFrame(index=frame.index)
    for column, prefix in zip(OI_COLUMNS, ("oi_contracts", "oi_base", "oi_usd")):
        values = pd.to_numeric(frame[column], errors="coerce")
        log_values = np.log(values.where(values > 0))
        out[f"{prefix}_change_1"] = log_values.diff()
        out[f"{prefix}_change_4"] = log_values.diff(4)
        mean = log_values.rolling(96, min_periods=96).mean()
        std = log_values.rolling(96, min_periods=96).std(ddof=0).replace(0, np.nan)
        out[f"{prefix}_zscore_96"] = (log_values - mean) / std
    return out.replace([np.inf, -np.inf], np.nan)


def _har_volatility_features(close: pd.Series) -> pd.DataFrame:
    """Causal HAR-style realized-volatility features from returns through t."""
    returns = np.log(close.astype(float)).diff()
    out = pd.DataFrame(index=close.index)
    for window in (4, 16, 96):  # 1h, 4h, and 24h on 15m candles
        realized_variance = returns.pow(2).rolling(window, min_periods=window).sum()
        out[f"har_log_rv_{window}"] = np.log(np.sqrt(realized_variance) + 1e-12)
    return out.replace([np.inf, -np.inf], np.nan)


def _future_realized_volatility(close: pd.Series) -> pd.Series:
    """At row t, target uses only returns t+1 ... t+4."""
    returns = np.log(close.astype(float)).diff()
    future_squared = sum(returns.shift(-step).pow(2) for step in range(1, HORIZON_BARS + 1))
    return np.sqrt(future_squared)


def run_open_interest_volatility_study(
    data_path: str,
    output_dir: str = "artifacts/open-interest-volatility-study",
) -> dict:
    path = Path(data_path)
    if not path.is_file():
        raise ValueError("aligned GRAMUSDT candle/OI CSV does not exist")
    frame = pd.read_csv(path, parse_dates=["open_time"])
    required = {
        "open_time", "open", "high", "low", "close", "volume", *OI_COLUMNS,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"aligned CSV missing columns: {sorted(missing)}")
    if len(frame) < MIN_SOURCE_ROWS:
        raise ValueError(f"study requires at least {MIN_SOURCE_ROWS:,} aligned rows")
    if frame["open_time"].isna().any() or not frame["open_time"].is_monotonic_increasing:
        raise ValueError("timestamps must be valid and strictly chronological")
    if frame["open_time"].duplicated().any():
        raise ValueError("duplicate timestamps are not allowed")
    delta = pd.to_datetime(frame["open_time"], utc=True).diff().dropna()
    if not (delta == pd.Timedelta(minutes=15)).all():
        raise ValueError("input must contain contiguous 15m GRAMUSDT rows")
    for column in ("open", "high", "low", "close", "volume", *OI_COLUMNS):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    numeric = frame[["open", "high", "low", "close", "volume", *OI_COLUMNS]].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError("aligned OHLCV and finalized OI values must all be finite")
    if (frame[["open", "high", "low", "close", *OI_COLUMNS]] <= 0).any().any():
        raise ValueError("prices and OI measures must be positive")
    if (frame["volume"] < 0).any():
        raise ValueError("volume must be non-negative")

    total_rows = len(frame)
    pre_holdout_end = int(total_rows * 0.70)
    # The final 30% is retired/untouched before any target or feature is built.
    pre = frame.iloc[:pre_holdout_end].copy().reset_index(drop=True)
    price_features = build_features(pre)
    har_features = _har_volatility_features(pre["close"])
    oi_features = _oi_features(pre)
    target = _future_realized_volatility(pre["close"])
    valid = (
        price_features.notna().all(axis=1)
        & har_features.notna().all(axis=1)
        & oi_features.notna().all(axis=1)
        & target.notna()
        & np.isfinite(target)
    )
    price_features = price_features.loc[valid].reset_index(drop=True)
    har_valid = har_features.loc[valid].reset_index(drop=True)
    oi_valid = oi_features.loc[valid].reset_index(drop=True)
    baseline_features = pd.concat([price_features, har_valid], axis=1)
    oi_without_usd = oi_valid[
        [column for column in oi_valid.columns
         if column.startswith(("oi_contracts_", "oi_base_"))]
    ]
    combined_features = pd.concat([baseline_features, oi_valid], axis=1)
    non_usd_features = pd.concat([baseline_features, oi_without_usd], axis=1)
    y = np.log(target.loc[valid].to_numpy(dtype=float) + 1e-12)
    if len(y) < 1200:
        raise ValueError("insufficient valid pre-holdout rows after feature warm-up")

    splitter = TimeSeriesSplit(n_splits=3, gap=HORIZON_BARS)
    folds = []
    for fold_number, (train_idx, test_idx) in enumerate(splitter.split(price_features), 1):
        fold_result = {"fold": fold_number}
        for name, features in (
            ("price_only", price_features),
            ("price_plus_har", baseline_features),
            ("price_har_plus_oi_without_usd", non_usd_features),
            ("price_har_plus_oi_with_usd", combined_features),
        ):
            model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            model.fit(features.iloc[train_idx], y[train_idx])
            predicted = model.predict(features.iloc[test_idx])
            fold_result[name] = {
                "train_rows": int(len(train_idx)),
                "test_rows": int(len(test_idx)),
                "mae_log_realized_volatility": float(mean_absolute_error(y[test_idx], predicted)),
                "r2_log_realized_volatility": float(r2_score(y[test_idx], predicted)),
            }
        base_mae = fold_result["price_plus_har"]["mae_log_realized_volatility"]
        for variant in ("without_usd", "with_usd"):
            oi_mae = fold_result[f"price_har_plus_oi_{variant}"]["mae_log_realized_volatility"]
            fold_result[f"oi_{variant}_mae_improvement_fraction"] = float(
                (base_mae - oi_mae) / base_mae if base_mae > 0 else 0.0
            )
        folds.append(fold_result)

    improvements_without_usd = [
        fold["oi_without_usd_mae_improvement_fraction"] for fold in folds
    ]
    improvements_with_usd = [
        fold["oi_with_usd_mae_improvement_fraction"] for fold in folds
    ]
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    report = {
        "symbol": "GRAMUSDT",
        "instrument": "GRAM-USDT-SWAP",
        "interval": "15m",
        "study": "open_interest_incremental_volatility_ablation",
        "target": "log realized volatility over next four 15m returns",
        "data": {
            "total_source_rows": total_rows,
            "pre_holdout_rows": pre_holdout_end,
            "excluded_retired_holdout_rows": total_rows - pre_holdout_end,
            "pre_holdout_sha256": _sha256(pre),
            "valid_pre_holdout_rows": int(len(y)),
        },
        "protocol": {
            "folds": 3,
            "split": "expanding chronological TimeSeriesSplit",
            "purge_gap_bars": HORIZON_BARS,
            "har_features": list(har_features.columns),
            "har_windows_bars": [4, 16, 96],
            "oi_features": list(oi_features.columns),
            "incremental_oi_reference_model": "price features + HAR realized-volatility features",
            "model": "StandardScaler + Ridge(alpha=10)",
            "model_and_hyperparameters_fixed": True,
            "target_uses_future_rows_only_after_feature_timestamp": True,
            "oi_values_are_finalized_exchange_observations": True,
            "directional_prediction": False,
            "retired_holdout_access": False,
        },
        "folds": folds,
        "summary": {
            "median_oi_mae_improvement_without_usd_fraction": float(
                np.median(improvements_without_usd)
            ),
            "positive_folds_without_usd": int(
                sum(value > 0 for value in improvements_without_usd)
            ),
            "supports_incremental_oi_value_without_usd": bool(
                all(value > 0 for value in improvements_without_usd)
            ),
            "median_oi_mae_improvement_with_usd_fraction": float(
                np.median(improvements_with_usd)
            ),
            "positive_folds_with_usd": int(
                sum(value > 0 for value in improvements_with_usd)
            ),
            "supports_incremental_oi_value_with_usd": bool(
                all(value > 0 for value in improvements_with_usd)
            ),
            "fold_count": len(folds),
        },
        "interpretation": (
            "Exploratory evidence only. A positive result is not a promotion gate; "
            "require more prospective observations and a separately frozen evaluation."
        ),
        "safety": {
            "paper_only": True,
            "real_orders_enabled": False,
            "forecast_creation_enabled": False,
            "champion_activated": False,
            "production_model_modified": False,
            "only_symbol": "GRAMUSDT",
        },
    }
    (root / "open_interest_volatility_study.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (root / "study_manifest.json").write_text(
        json.dumps({
            "symbol": "GRAMUSDT",
            "interval": "15m",
            "pre_holdout_sha256": report["data"]["pre_holdout_sha256"],
            "holdout_accessed": False,
            "paper_only": True,
            "champion_activated": False,
        }, indent=2),
        encoding="utf-8",
    )
    return report
