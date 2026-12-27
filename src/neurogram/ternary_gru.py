"""Isolated three-class GRAMUSDT GRU abstention research.

This module is deliberately separate from production training. It reads only the
first 70% of the supplied 15m archive before constructing features or labels.
It never accesses the retired holdout, exchange APIs, forecasts, or live orders.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, log_loss
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import load_config
from .fusion import build_fusion_features
from .label_study import (
    ATR_MULTIPLIER,
    COST_STRESS_MULTIPLIERS,
    HORIZON_BARS,
    PROBABILITY_THRESHOLD,
    build_triple_barrier_labels,
)
from .model import TernaryGRAMGRU

CLASS_LABELS = (-1, 0, 1)  # DOWN, NEUTRAL, UP
CLASS_NAMES = ("down", "neutral", "up")
SEQUENCE_LENGTH = 64
HIDDEN_SIZE = 16
DROPOUT = 0.35
WEIGHT_DECAY = 0.05
MAX_EPOCHS = 40
PATIENCE = 7
BATCH_SIZE = 64
LEARNING_RATE = 0.001
MIN_TRADES_WARNING = 30
UNCERTAINTY_MARGIN_FRACTION = 0.25


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _class_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels.astype(int), minlength=3).astype(float)
    if (counts == 0).any():
        raise ValueError("each training era must contain DOWN, NEUTRAL, and UP labels")
    weights = counts.sum() / (3.0 * counts)
    return weights / weights.mean()


def _correct_weighted_probabilities(probabilities: np.ndarray,
                                    weights: np.ndarray) -> np.ndarray:
    """Undo class-weight posterior distortion for all three classes."""
    probs = np.asarray(probabilities, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if probs.ndim != 2 or probs.shape[1] != 3 or weights.shape != (3,):
        raise ValueError("three-class probabilities and weights are required")
    if (not np.isfinite(probs).all() or (probs < 0).any()
            or not np.isfinite(weights).all() or (weights <= 0).any()):
        raise ValueError("probabilities and weights must be finite and valid")
    corrected = probs / weights[None, :]
    totals = corrected.sum(axis=1, keepdims=True)
    return np.divide(corrected, totals, out=np.full_like(corrected, 1 / 3),
                     where=totals > 0)


def _fixed_horizon_targets(frame: pd.DataFrame, neutral_hurdle: float) -> pd.DataFrame:
    opens = frame["open"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    labels = np.full(len(frame), np.nan, dtype=float)
    rewards = np.full(len(frame), np.nan, dtype=float)
    for i in range(len(frame) - HORIZON_BARS):
        entry = opens[i + 1]
        gross = closes[i + HORIZON_BARS] / entry - 1.0
        rewards[i] = gross
        labels[i] = 1 if gross > neutral_hurdle else (-1 if gross < -neutral_hurdle else 0)
    return pd.DataFrame({"label": labels, "gross_return": rewards}, index=frame.index)


def _outer_folds(eligible: np.ndarray, train_end: int) -> list[dict]:
    first = max(SEQUENCE_LENGTH, int(train_end * 0.5))
    boundaries = np.linspace(first, train_end, 4, dtype=int)
    folds = []
    for fold_id in range(3):
        start, end = int(boundaries[fold_id]), int(boundaries[fold_id + 1])
        train = eligible[(eligible >= SEQUENCE_LENGTH - 1) & (eligible < start - HORIZON_BARS)]
        valid = eligible[(eligible >= start) & (eligible < end - HORIZON_BARS)]
        folds.append({
            "fold": fold_id + 1, "start": start, "end": end,
            "train_targets": train, "validation_targets": valid,
        })
    return folds


def _decision_probabilities(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    """Return -1/0/+1; zero means abstain."""
    probs = np.asarray(probabilities, dtype=float)
    if probs.ndim != 2 or probs.shape[1] != 3:
        raise ValueError("probabilities must have DOWN, NEUTRAL, UP columns")
    decisions = np.zeros(len(probs), dtype=np.int8)
    down, neutral, up = probs[:, 0], probs[:, 1], probs[:, 2]
    long_mask = (up >= threshold) & (up > neutral) & (up > down)
    short_mask = (down >= threshold) & (down > neutral) & (down > up)
    decisions[long_mask] = 1
    decisions[short_mask] = -1
    return decisions


def _trade_metrics(indices: np.ndarray, decisions: np.ndarray, rewards: np.ndarray,
                   cost: float) -> dict:
    trades = []
    next_entry = 0
    for idx, direction in zip(indices, decisions, strict=True):
        if direction == 0 or idx < next_entry or idx >= len(rewards):
            continue
        gross = rewards[idx]
        if not np.isfinite(gross):
            continue
        net = float(direction * gross - cost)
        trades.append(net)
        next_entry = int(idx + HORIZON_BARS)
    if not trades:
        return {
            "trades": 0, "win_rate": 0.0, "net_return": 0.0,
            "profit_factor": 0.0, "max_drawdown": 0.0,
            "mean_net_return": 0.0,
        }
    values = np.asarray(trades, dtype=float)
    equity = np.cumprod(1.0 + values)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    gains = float(values[values > 0].sum())
    losses = float(-values[values < 0].sum())
    return {
        "trades": int(len(values)),
        "win_rate": float((values > 0).mean()),
        "net_return": float(equity[-1] - 1.0),
        "profit_factor": float(gains / losses) if losses > 0 else (999.0 if gains > 0 else 0.0),
        "max_drawdown": float(np.max(1.0 - equity / peaks)),
        "mean_net_return": float(values.mean()),
    }


def _classification_report(y_true: np.ndarray, probabilities: np.ndarray) -> dict:
    predicted = np.asarray(CLASS_LABELS)[probabilities.argmax(axis=1)]
    class_indices = np.searchsorted(CLASS_LABELS, y_true)
    one_hot = np.eye(3)[class_indices]
    brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    accuracy = float(np.mean(predicted == y_true))
    confidence = probabilities.max(axis=1)
    bin_ids = np.minimum((confidence * 10).astype(int), 9)
    ece = 0.0
    for bin_id in range(10):
        mask = bin_ids == bin_id
        if mask.any():
            ece += float(mask.mean()) * abs(
                float(confidence[mask].mean())
                - float((predicted[mask] == y_true[mask]).mean())
            )
    return {
        "accuracy": accuracy,
        "brier_score": brier,
        "log_loss": float(log_loss(class_indices, probabilities, labels=[0, 1, 2])),
        "expected_calibration_error_top_label_10_bins": float(ece),
        "confusion_matrix_down_neutral_up": confusion_matrix(
            y_true, predicted, labels=list(CLASS_LABELS)
        ).tolist(),
        "class_distribution": {
            name: float(np.mean(y_true == label))
            for name, label in zip(CLASS_NAMES, CLASS_LABELS, strict=True)
        },
    }


def _inner_epoch_selection(x_raw: np.ndarray, y: np.ndarray, train_targets: np.ndarray,
                           seed: int) -> tuple[int, dict]:
    fraction = 0.20
    split_pos = int(len(train_targets) * (1.0 - fraction))
    if split_pos <= 0 or split_pos >= len(train_targets):
        raise ValueError("outer training era is too small for nested epoch selection")
    inner_start = int(train_targets[split_pos])
    inner_train = train_targets[train_targets < inner_start - HORIZON_BARS]
    inner_valid = train_targets[train_targets >= inner_start]
    if (len(inner_train) < 100 or len(inner_valid) < 30
            or np.unique(y[inner_train]).size != 3
            or np.unique(y[inner_valid]).size != 3):
        raise ValueError("inner split lacks sufficient samples from all three classes")

    scaler_end = inner_start - HORIZON_BARS
    scaler = StandardScaler().fit(x_raw[:scaler_end])
    scaled = scaler.transform(x_raw).astype(np.float32)
    train_x = torch.from_numpy(np.stack([
        scaled[i-SEQUENCE_LENGTH+1:i+1] for i in inner_train
    ]))
    train_y = torch.from_numpy((y[inner_train] + 1).astype(np.int64))
    valid_x = torch.from_numpy(np.stack([
        scaled[i-SEQUENCE_LENGTH+1:i+1] for i in inner_valid
    ]))
    valid_y = torch.from_numpy((y[inner_valid] + 1).astype(np.int64))
    weights = _class_weights(train_y.numpy())
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    _seed(seed)
    model = TernaryGRAMGRU(x_raw.shape[1], HIDDEN_SIZE, DROPOUT)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    loader = DataLoader(
        TensorDataset(train_x, train_y), batch_size=BATCH_SIZE, shuffle=True
    )
    best_loss, best_epoch, stale = float("inf"), 0, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = float(criterion(model(valid_x), valid_y))
        if validation_loss < best_loss - 1e-5:
            best_loss, best_epoch, stale = validation_loss, epoch + 1, 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    if best_epoch == 0:
        raise RuntimeError("nested epoch selection did not produce a checkpoint")
    return best_epoch, {
        "method": "purged_chronological_inner_validation_then_outer_train_refit",
        "inner_train_targets": int(len(inner_train)),
        "inner_validation_targets": int(len(inner_valid)),
        "inner_validation_start": inner_start,
        "best_epoch": best_epoch,
        "best_inner_validation_loss": best_loss,
        "outer_validation_used_for_early_stopping": False,
        "scaler_fit_end_exclusive": scaler_end,
    }


def _fit_outer_models(x_raw: np.ndarray, y: np.ndarray, train_targets: np.ndarray,
                      validation_targets: np.ndarray, seed: int) -> tuple:
    if (len(train_targets) < 500 or len(validation_targets) < 100
            or np.unique(y[train_targets]).size != 3
            or np.unique(y[validation_targets]).size != 3):
        raise ValueError("outer fold lacks sufficient samples from all three classes")
    fold_start = int(validation_targets.min())
    outer_scaler = StandardScaler().fit(x_raw[:fold_start - HORIZON_BARS])
    scaled = outer_scaler.transform(x_raw).astype(np.float32)
    y_train = (y[train_targets] + 1).astype(np.int64)
    weights = _class_weights(y_train)

    logistic = LogisticRegression(
        C=0.1, max_iter=1000, class_weight={i: float(w) for i, w in enumerate(weights)},
        random_state=seed,
    )
    logistic.fit(scaled[train_targets], y_train)
    raw_logistic = logistic.predict_proba(scaled[validation_targets])
    logistic_probs = _correct_weighted_probabilities(raw_logistic, weights)

    best_epoch, epoch_meta = _inner_epoch_selection(
        x_raw, y, train_targets, seed + 1000
    )
    train_x = torch.from_numpy(np.stack([
        scaled[i-SEQUENCE_LENGTH+1:i+1] for i in train_targets
    ]))
    train_y = torch.from_numpy(y_train)
    valid_x = torch.from_numpy(np.stack([
        scaled[i-SEQUENCE_LENGTH+1:i+1] for i in validation_targets
    ]))
    _seed(seed + 10000)
    model = TernaryGRAMGRU(x_raw.shape[1], HIDDEN_SIZE, DROPOUT)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    loader = DataLoader(
        TensorDataset(train_x, train_y), batch_size=BATCH_SIZE, shuffle=True
    )
    for _ in range(best_epoch):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    model.eval()
    with torch.no_grad():
        gru_probs = torch.softmax(model(valid_x), dim=1).cpu().numpy()
    gru_probs = _correct_weighted_probabilities(gru_probs, weights)

    return (
        gru_probs, logistic_probs, scaled, model, logistic,
        {**epoch_meta, "outer_train_targets": int(len(train_targets)),
         "outer_validation_targets": int(len(validation_targets)),
         "outer_scaler_fit_end_exclusive": fold_start - HORIZON_BARS},
    )


def run_ternary_gru_study(
    data_path: str,
    output_dir: str = "artifacts/ternary-gru-study",
    seed: int = 42,
) -> dict:
    """Compare compact three-class GRU16 with multinomial logistic on GRAMUSDT."""
    if seed < 0 or seed > 2_147_483_647:
        raise ValueError("seed must be between 0 and 2147483647")
    path = Path(data_path)
    if not path.is_file():
        raise ValueError("GRAMUSDT candle CSV does not exist")
    cfg = load_config()
    if (cfg["market"]["symbol"] != "GRAMUSDT"
            or cfg["market"]["interval"] != "15m"
            or cfg["market"]["exchange"] != "okx"
            or cfg["evaluation"]["paper_only"] is not True):
        raise ValueError("ternary research is locked to paper-only GRAMUSDT 15m on OKX")
    if (int(cfg["labels"]["horizon_bars"]) != HORIZON_BARS
            or int(cfg["training"]["sequence_length"]) != SEQUENCE_LENGTH):
        raise ValueError("config horizon/sequence length differs from the frozen experiment")
    round_trip_cost = 2 * (
        float(cfg["evaluation"]["fee_rate_per_side"])
        + float(cfg["evaluation"]["slippage_rate_per_side"])
    )
    min_net_edge = float(cfg["labels"].get("min_net_edge", 0.0))
    neutral_hurdle = max(
        float(cfg["labels"]["neutral_band"]), round_trip_cost + min_net_edge
    )
    source = pd.read_csv(path, parse_dates=["open_time"])
    required = {"open_time", "open", "high", "low", "close", "volume"}
    if not required.issubset(source.columns) or len(source) < 3000:
        raise ValueError("study requires at least 3,000 GRAMUSDT 15m OHLCV candles")
    cutoff = int(len(source) * 0.70)
    frame = source.iloc[:cutoff].copy().reset_index(drop=True)
    pre_holdout_frame_sha256 = hashlib.sha256(
        frame.to_csv(index=False).encode("utf-8")
    ).hexdigest()
    # Only the permitted first 70% is validated or used beyond this point.
    times = pd.to_datetime(frame["open_time"], utc=True)
    if not times.is_monotonic_increasing or times.duplicated().any():
        raise ValueError("pre-holdout candles must be strictly chronological")
    if not (times.diff().dropna() == pd.Timedelta(minutes=15)).all():
        raise ValueError("pre-holdout candles must be contiguous 15m bars")
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if not np.isfinite(frame[["open", "high", "low", "close", "volume"]]).all().all():
        raise ValueError("pre-holdout OHLCV must be finite")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any() or (frame["volume"] < 0).any():
        raise ValueError("pre-holdout prices must be positive and volume non-negative")

    # The 17 base 15m features are technical + mathematical; exclude news and MTF.
    fused = build_fusion_features(frame, news_events=[])
    excluded = ("mtf_", "news_", "technical_score", "mathematical_score",
                "news_score", "fusion_score", "fusion_agreement",
                "fusion_confidence")
    feature_columns = [
        name for name in fused.columns
        if not any(name.startswith(prefix) for prefix in excluded)
    ]
    features = fused.loc[:, feature_columns].replace([np.inf, -np.inf], np.nan).ffill()
    valid_feature_rows = np.flatnonzero(features.notna().all(axis=1).to_numpy())
    if not len(valid_feature_rows):
        raise ValueError("the 17 base 15m features have no complete rows")
    first_valid = int(valid_feature_rows[0])
    features = features.iloc[first_valid:].reset_index(drop=True)
    frame = frame.iloc[first_valid:].reset_index(drop=True)
    if len(feature_columns) != 17:
        raise ValueError(f"expected exactly 17 base 15m features, found {len(feature_columns)}")

    fixed = _fixed_horizon_targets(frame, neutral_hurdle)
    atr = features["atr_pct_14"]
    barrier = build_triple_barrier_labels(frame, atr)
    x_raw = features.to_numpy(dtype=np.float32)
    train_end = len(frame)  # frame was already cut to the first 70% of source history
    if train_end <= SEQUENCE_LENGTH * 4:
        raise ValueError("insufficient pre-holdout rows after feature warm-up")
    results = {}
    for variant, target in (("fixed_horizon", fixed), ("triple_barrier", barrier)):
        y_raw = target["label"].to_numpy(dtype=float)
        reward = target["gross_return"].to_numpy(dtype=float)
        eligible = np.flatnonzero(np.isfinite(y_raw) & (np.arange(len(y_raw)) < train_end))
        y = y_raw.copy()
        y[~np.isfinite(y)] = 0
        folds = _outer_folds(eligible, train_end)
        fold_results = []
        for fold in folds:
            try:
                gru_probs, logistic_probs, scaled, model, logistic_model, meta = _fit_outer_models(
                    x_raw, y, fold["train_targets"], fold["validation_targets"],
                    seed + fold["fold"] * 100,
                )
                valid_y = y[fold["validation_targets"]].astype(int)
                gru_classification = _classification_report(valid_y, gru_probs)
                logistic_classification = _classification_report(valid_y, logistic_probs)
                inference_indices = np.arange(
                    max(fold["start"], SEQUENCE_LENGTH - 1),
                    max(max(fold["start"], SEQUENCE_LENGTH - 1),
                        fold["end"] - HORIZON_BARS),
                    dtype=int,
                )
                inference_x = torch.from_numpy(np.stack([
                    scaled[i-SEQUENCE_LENGTH+1:i+1] for i in inference_indices
                ]))
                with torch.no_grad():
                    gru_inference = torch.softmax(model(inference_x), dim=1).cpu().numpy()
                # Reuse the outer-training prior correction for the GRU probabilities.
                train_y = (y[fold["train_targets"]] + 1).astype(int)
                weights = _class_weights(train_y)
                gru_inference = _correct_weighted_probabilities(gru_inference, weights)
                logistic_inference = _correct_weighted_probabilities(
                    logistic_model.predict_proba(scaled[inference_indices]), weights
                )
                fold_models = {}
                for model_name, probs in (("gru16", gru_inference),
                                          ("multinomial_logistic", logistic_inference)):
                    decisions = _decision_probabilities(probs, PROBABILITY_THRESHOLD)
                    fixed_metrics = _trade_metrics(
                        inference_indices, decisions, reward, round_trip_cost
                    )
                    stress = {
                        f"{multiplier:.1f}x": {
                            "cost_fraction": round_trip_cost * multiplier,
                            "metrics": _trade_metrics(
                                inference_indices, decisions, reward,
                                round_trip_cost * multiplier,
                            ),
                        }
                        for multiplier in COST_STRESS_MULTIPLIERS
                    }
                    finite_reward = reward[fold["train_targets"]]
                    finite_reward = finite_reward[np.isfinite(finite_reward)]
                    reward_scale = float(np.median(np.abs(finite_reward))) if len(finite_reward) else 0.0
                    margin = UNCERTAINTY_MARGIN_FRACTION * reward_scale
                    cost_aware = np.zeros(len(probs), dtype=np.int8)
                    for i, p in enumerate(probs):
                        direction = 1 if p[2] > p[0] else -1
                        directional, opposite = (p[2], p[0]) if direction == 1 else (p[0], p[2])
                        if (directional > p[1] and directional > opposite
                                and (directional - opposite) * reward_scale
                                > round_trip_cost + margin):
                            cost_aware[i] = direction
                    fold_models[model_name] = {
                        "classification": (gru_classification if model_name == "gru16"
                                           else logistic_classification),
                        "fixed_abstention_policy": fixed_metrics,
                        "abstention_rate": float(np.mean(decisions == 0)),
                        "cost_stress": stress,
                        "cost_aware_gate": _trade_metrics(
                            inference_indices, cost_aware, reward, round_trip_cost
                        ),
                        "cost_aware_reward_scale_training_only": reward_scale,
                        "cost_aware_uncertainty_margin_training_only": margin,
                    }
                fold_results.append({
                    "fold": fold["fold"], "status": "completed",
                    "epoch_selection": meta,
                    "ambiguous_barrier_events": int(
                        np.sum(np.isnan(reward[fold["validation_targets"]]))
                    ) if variant == "triple_barrier" else 0,
                    "models": fold_models,
                    "no_signal_reference": {
                        "trades": 0, "net_return": 0.0,
                        "profit_factor": 0.0, "max_drawdown": 0.0,
                        "interpretation": "always flat; not a profitability claim",
                    },
                    "validation_rows": int(len(fold["validation_targets"])),
                    "inference_rows": int(len(inference_indices)),
                    "low_sample_warning": {
                        name: model_result["fixed_abstention_policy"]["trades"] < MIN_TRADES_WARNING
                        for name, model_result in fold_models.items()
                    },
                })
            except (ValueError, RuntimeError) as exc:
                fold_results.append({
                    "fold": fold["fold"], "status": "insufficient_data",
                    "reason": str(exc), "validation_rows": int(len(fold["validation_targets"])),
                    "models": {},
                })
        results[variant] = {"fold_count": len(fold_results), "folds": fold_results}

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    report = {
        "symbol": "GRAMUSDT", "instrument": "GRAM-USDT-SWAP",
        "source": "OKX", "interval": "15m",
        "study": "three_class_gru16_vs_multinomial_logistic_abstention",
        "training_seed": int(seed),
        "data": {
            "source_rows": int(len(source)),
            "pre_holdout_rows_before_feature_construction": int(cutoff),
            "excluded_validation_and_retired_holdout_rows": int(len(source) - cutoff),
            "feature_count": len(feature_columns), "feature_names": feature_columns,
            "pre_holdout_data_sha256": pre_holdout_frame_sha256,
        },
        "protocol": {
            "outer_folds": 3, "purge_bars": HORIZON_BARS,
            "inner_validation_fraction": 0.20,
            "epoch_selection": "purged_chronological_inner_validation_then_outer_train_refit",
            "models": {
                "gru16": {"hidden_size": HIDDEN_SIZE, "dropout": DROPOUT,
                          "weight_decay": WEIGHT_DECAY, "max_epochs": MAX_EPOCHS,
                          "patience": PATIENCE},
                "baseline": "multinomial LogisticRegression C=0.1",
            },
            "classes": ["DOWN", "NEUTRAL", "UP"],
            "fixed_horizon_neutral_hurdle": neutral_hurdle,
            "round_trip_cost_fraction": round_trip_cost,
            "minimum_net_edge": min_net_edge,
            "triple_barrier": {
                "distance": f"{ATR_MULTIPLIER} * decision-time ATR(14)",
                "vertical_horizon_bars": HORIZON_BARS,
                "same_candle_double_touch": "neutral label; ambiguous reward excluded",
            },
            "decision_policy": (
                "LONG iff P(UP)>=0.60 and exceeds P(NEUTRAL),P(DOWN); "
                "SHORT iff P(DOWN)>=0.60 and exceeds P(NEUTRAL),P(UP); otherwise abstain"
            ),
            "cost_stress_multipliers": list(COST_STRESS_MULTIPLIERS),
            "class_weight_posterior_correction": "divide each class probability by its fold-local loss weight, then renormalize",
            "cost_aware_gate": (
                "(P(direction)-P(opposite))*training-fold median absolute reward "
                "> round-trip cost + 25% of that reward scale"
            ),
            "threshold_tuning": False, "outer_validation_used_for_early_stopping": False,
            "retired_holdout_access": False,
        },
        "results": results,
        "safety": {
            "paper_only": True, "real_orders_enabled": False,
            "forecast_creation_enabled": False, "champion_activated": False,
            "production_model_modified": False,
        },
    }
    report_path = root / "ternary_gru_study.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest = {
        "symbol": "GRAMUSDT", "interval": "15m",
        "training_seed": int(seed),
        "pre_holdout_rows": int(cutoff), "holdout_accessed": False,
        "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "paper_only": True, "real_orders_enabled": False,
        "champion_activated": False,
    }
    (root / "study_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return report

