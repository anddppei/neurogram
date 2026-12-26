"""Fixed-protocol tree-model benchmark for GRAMUSDT paper research.

Compares XGBoost and CatBoost against the existing LogisticRegression baseline.
No exchange execution, holdout inspection, tuning, or production activation occurs.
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_sha256(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()


def _aligned_probabilities(model, x: np.ndarray) -> np.ndarray:
    """Return probabilities in stable short/neutral/long order."""
    raw = np.asarray(model.predict_proba(x), dtype=float)
    classes = [int(value) for value in model.classes_]
    result = np.zeros((len(x), 3), dtype=float)
    # Training labels are encoded as short=0, neutral=1, long=2.
    for column, label in enumerate((0, 1, 2)):
        if label in classes:
            result[:, column] = raw[:, classes.index(label)]
    totals = result.sum(axis=1, keepdims=True)
    if not np.isfinite(result).all() or (totals <= 0).any():
        raise ValueError("model produced invalid class probabilities")
    return result / totals


def _classification_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict:
    encoded = y_true.astype(int) + 1
    predicted = probabilities.argmax(axis=1) - 1
    one_hot = np.eye(3, dtype=float)[encoded]
    return {
        "accuracy": float((predicted == y_true).mean()),
        "log_loss": float(log_loss(encoded, probabilities, labels=[0, 1, 2])),
        "multiclass_brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
    }


def _make_models():
    # Deliberately fixed, modest-capacity configurations; no search or tuning.
    from catboost import CatBoostClassifier
    from xgboost import XGBClassifier

    return {
        "logistic_regression": "baseline",
        "xgboost": XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            n_estimators=160,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=2,
        ),
        "catboost": CatBoostClassifier(
            loss_function="MultiClass",
            iterations=160,
            depth=4,
            learning_rate=0.03,
            l2_leaf_reg=5.0,
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
            thread_count=2,
        ),
    }


def run_tree_model_benchmark(
    data_path: str,
    output_dir: str = "artifacts/tree-model-benchmark",
) -> dict:
    """Benchmark fixed models on three expanding, purged chronological folds.

    Only the first 70% of the CSV is read into the research frame. The final
    30% (including the retired historical holdout) is excluded before features
    and labels are built.
    """
    path = Path(data_path)
    if not path.is_file():
        raise ValueError("GRAMUSDT candle CSV does not exist")
    source = pd.read_csv(path, parse_dates=["open_time"])
    required = {"open_time", "open", "high", "low", "close", "volume"}
    if not required.issubset(source.columns):
        raise ValueError(f"candle CSV missing columns: {sorted(required - set(source.columns))}")
    if len(source) < 3000:
        raise ValueError("benchmark requires at least 3,000 GRAMUSDT 15m candles")
    total_rows = len(source)
    cutoff = int(total_rows * 0.70)
    frame = source.iloc[:cutoff].copy().reset_index(drop=True)
    del source
    if not frame["open_time"].is_monotonic_increasing or frame["open_time"].duplicated().any():
        raise ValueError("pre-holdout candles must be strictly chronological without duplicates")
    delta = pd.to_datetime(frame["open_time"], utc=True).diff().dropna()
    if not (delta == pd.Timedelta(minutes=15)).all():
        raise ValueError("pre-holdout GRAMUSDT candles must be contiguous 15m bars")
    volume = pd.to_numeric(frame["volume"], errors="coerce")
    if not np.isfinite(volume.to_numpy(dtype=float)).all() or (volume < 0).any():
        raise ValueError("volume must be finite and non-negative")

    features = build_features(frame).copy()
    # Match the feature treatment used by the prior controlled label study.
    features["volume_change"] = np.log1p(volume).diff()
    features = features.replace([np.inf, -np.inf], np.nan)
    targets = _build_baseline_labels(frame, HORIZON_BARS)
    valid = features.notna().all(axis=1).to_numpy() & targets["label"].notna().to_numpy()
    x = features.to_numpy(dtype=np.float64)
    y = targets["label"].to_numpy(dtype=float)
    gross = targets["gross_return"].to_numpy(dtype=float)
    folds = _folds(len(frame), len(frame), HORIZON_BARS)
    if len(folds) != 3:
        raise ValueError("could not construct three chronological purged folds")

    models = _make_models()
    results = {name: {"folds": []} for name in models}
    for fold in folds:
        train_idx = fold["train_idx"]
        validation_idx = fold["validation_idx"]
        train_idx = train_idx[valid[train_idx]]
        validation_idx = validation_idx[valid[validation_idx]]
        if len(train_idx) < 500 or len(validation_idx) < 100:
            raise ValueError(f"fold {fold['fold']} has insufficient valid rows")
        # Map short/neutral/long to 0/1/2 for tree libraries.
        y_train = y[train_idx].astype(int) + 1
        y_validation = y[validation_idx].astype(int)
        finite_rewards = gross[train_idx][np.isfinite(gross[train_idx])]
        if len(finite_rewards) < 100:
            raise ValueError("training fold has insufficient reward observations")
        reward_scale = float(np.median(np.abs(finite_rewards)))
        if not np.isfinite(reward_scale) or reward_scale <= 0:
            raise ValueError("training fold reward scale is invalid")

        for name, prototype in models.items():
            if name == "logistic_regression":
                scaler = StandardScaler().fit(x[train_idx])
                x_train = scaler.transform(x[train_idx])
                x_validation = scaler.transform(x[validation_idx])
                model = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
                model.fit(x_train, y_train)
            else:
                model = prototype
                model.fit(x[train_idx], y_train)
                x_validation = x[validation_idx]
            probabilities = _aligned_probabilities(model, x_validation)
            fold_result = {
                "fold": fold["fold"],
                "training_rows": int(len(train_idx)),
                "validation_rows": int(len(validation_idx)),
                "training_reward_scale": reward_scale,
                **_classification_metrics(y_validation, probabilities),
                "paper": _paper_metrics(
                    validation_idx,
                    probabilities,
                    reward_scale,
                    PROBABILITY_THRESHOLD,
                    False,
                    gross,
                ),
            }
            results[name]["folds"].append(fold_result)

    for name, result in results.items():
        result["fold_count"] = len(result["folds"])
        result["median_net_return"] = float(np.median([
            item["paper"]["net_return"] for item in result["folds"]
        ]))
        result["median_profit_factor"] = float(np.median([
            item["paper"]["profit_factor"] for item in result["folds"]
        ]))
        result["total_trades"] = int(sum(item["paper"]["trades"] for item in result["folds"]))
        result["positive_folds"] = int(sum(
            item["paper"]["net_return"] > 0 for item in result["folds"]
        ))

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    report = {
        "symbol": "GRAMUSDT",
        "interval": "15m",
        "source": "OKX",
        "study": "fixed_horizon_tree_model_benchmark",
        "data": {
            "total_source_rows": total_rows,
            "pre_holdout_rows_before_feature_engineering": cutoff,
            "excluded_validation_and_retired_holdout_rows": total_rows - cutoff,
            "feature_count": int(features.shape[1]),
            "feature_names": list(features.columns),
            "pre_holdout_data_sha256": _frame_sha256(frame),
        },
        "protocol": {
            "folds": 3,
            "chronological": True,
            "purge_bars": HORIZON_BARS,
            "horizon_bars": HORIZON_BARS,
            "entry": "next 15m candle open after decision candle closes",
            "exit": "close of fourth future candle",
            "round_trip_cost_fraction": ROUND_TRIP_COST,
            "fixed_probability_threshold": PROBABILITY_THRESHOLD,
            "trade_policy": "directional class probability >= 0.60 and greater than neutral",
            "models": {
                "logistic_regression": "C=0.1, fold-local StandardScaler",
                "xgboost": "160 trees, depth 3, learning rate 0.03, fixed seed 42",
                "catboost": "160 iterations, depth 4, learning rate 0.03, fixed seed 42",
            },
            "hyperparameter_tuning": False,
            "threshold_tuning": False,
            "retired_holdout_access": False,
            "same_features_and_folds": True,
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
    report_path = root / "tree_model_benchmark.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest = {
        "symbol": "GRAMUSDT",
        "interval": "15m",
        "pre_holdout_data_sha256": report["data"]["pre_holdout_data_sha256"],
        "report_sha256": _sha256(report_path),
        "holdout_accessed": False,
        "paper_only": True,
        "real_orders_enabled": False,
        "champion_activated": False,
    }
    (root / "study_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return report
