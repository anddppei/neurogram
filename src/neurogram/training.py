"""Leakage-aware GRAMUSDT sequence training and paper evaluation."""
from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dataset import make_labels
from .evaluation import classification_metrics, net_round_trip_return
from .fusion import build_fusion_features, build_multi_timeframe_features
from .model import GRAMGRU


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _inference_indices(start: int, end: int, horizon: int, sequence_length: int) -> np.ndarray:
    """Return every feature-ready decision bar whose full forward horizon is in-split."""
    first = max(int(start), int(sequence_length) - 1)
    stop = max(first, int(end) - int(horizon))
    return np.arange(first, stop, dtype=int)


def _build_walk_forward_folds(eligible_targets: np.ndarray, train_end: int,
                               sequence_length: int, horizon: int,
                               n_splits: int = 3, min_train_fraction: float = 0.5) -> list[dict]:
    """Build expanding, chronological folds wholly inside the training partition.

    Validation outcomes are purged at each fold boundary. Feature sequences may
    look backward across the boundary (as they would in production), but labels
    used for fitting must finish before the validation segment begins.
    """
    targets = np.asarray(eligible_targets, dtype=int)
    if n_splits < 2 or not 0 < min_train_fraction < 1:
        raise ValueError("n_splits must be >=2 and min_train_fraction must be in (0, 1)")
    if sequence_length < 1 or horizon < 1 or train_end < 1:
        raise ValueError("sequence_length, horizon, and train_end must be positive")
    first_validation = max(sequence_length, int(train_end * min_train_fraction))
    boundaries = np.linspace(first_validation, train_end, n_splits + 1, dtype=int)
    folds = []
    for fold_id in range(n_splits):
        start, end = int(boundaries[fold_id]), int(boundaries[fold_id + 1])
        if end <= start:
            continue
        train = targets[(targets >= sequence_length - 1) & (targets < start - horizon)]
        validation = targets[(targets >= start) & (targets < end - horizon)]
        if len(train) == 0 or len(validation) == 0:
            continue
        folds.append({
            "fold": fold_id + 1,
            "train_start": int(sequence_length - 1),
            "train_end": start - horizon,
            "validation_start": start,
            "validation_end": end - horizon,
            "train_targets": train,
            "validation_targets": validation,
        })
    return folds


def _correct_class_weighted_probabilities(probabilities: np.ndarray,
                                           class_weights: np.ndarray) -> np.ndarray:
    """Undo the posterior distortion introduced by weighted cross-entropy.

    With class-weighted cross-entropy, the model estimates a reweighted posterior
    q(y=1|x). Dividing each class posterior by its training loss weight recovers
    the corresponding unweighted posterior estimate before threshold selection.
    This is a deterministic prior correction, not a fit on validation or test data.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    class_weights = np.asarray(class_weights, dtype=float)
    if class_weights.shape != (2,) or not np.isfinite(class_weights).all() or (class_weights <= 0).any():
        raise ValueError("class_weights must contain two finite positive values")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("probabilities must be finite values between 0 and 1")
    weighted_down = (1.0 - probabilities) / class_weights[0]
    weighted_up = probabilities / class_weights[1]
    denominator = weighted_down + weighted_up
    return np.divide(weighted_up, denominator, out=np.full_like(weighted_up, 0.5),
                     where=denominator > 0)


def _feature_ablation_diagnostics(model, validation_x: torch.Tensor,
                                     validation_y: torch.Tensor,
                                     feature_names: list[str], criterion) -> dict:
    """Measure fold-local validation sensitivity by neutralizing one feature group.

    Standardized zero is the fold-training mean. This is an inference-only
    diagnostic: it does not retrain, select thresholds, or authorize a candidate.
    """
    model.eval()
    with torch.no_grad():
        baseline_logits = model(validation_x)
        baseline_loss = float(criterion(baseline_logits, validation_y))
        baseline_accuracy = float(
            (baseline_logits.argmax(dim=1) == validation_y).float().mean()
        )
        groups = {}
        for interval in ("1m", "5m", "1H", "4H", "1D", "1W"):
            columns = [i for i, name in enumerate(feature_names)
                       if name.startswith(f"mtf_{interval}_")]
            if columns:
                groups[interval] = columns
        results = {}
        for interval, columns in groups.items():
            ablated = validation_x.clone()
            ablated[:, :, columns] = 0.0
            logits = model(ablated)
            loss = float(criterion(logits, validation_y))
            accuracy = float((logits.argmax(dim=1) == validation_y).float().mean())
            results[interval] = {
                "feature_count": len(columns),
                "validation_loss": loss,
                "loss_delta_vs_full": loss - baseline_loss,
                "accuracy": accuracy,
                "accuracy_delta_vs_full": accuracy - baseline_accuracy,
            }
    return {
        "method": "fold_local_zero_at_training_mean_inference_ablation",
        "baseline_validation_loss": baseline_loss,
        "baseline_accuracy": baseline_accuracy,
        "groups": results,
        "interpretation": "Exploratory sensitivity only; correlated features and no-retraining effects limit causal interpretation.",
    }


def _paper_metrics(frame: pd.DataFrame, indices: np.ndarray, probabilities: np.ndarray,
                   threshold: float, fee: float, slippage: float, horizon: int) -> dict:
    """Evaluate post-close signals with executable next-open entries.

    The classifier close-to-close label is unchanged, but paper returns include
    the gap between the signal close and the next candle executable open.
    Positions exit at the close of the configured horizon candle.
    """
    if "open" not in frame.columns or "close" not in frame.columns:
        raise ValueError("Paper execution requires open and close candle prices")
    open_prices = frame["open"].to_numpy(dtype=float)
    close_prices = frame["close"].to_numpy(dtype=float)
    trades = []
    next_entry_index = 0
    for idx, probability in zip(indices, probabilities):
        if idx < next_entry_index:
            continue
        direction = 1 if probability >= threshold else (-1 if probability <= 1 - threshold else 0)
        if direction == 0 or idx + horizon >= len(close_prices) or idx + 1 >= len(open_prices):
            continue
        entry_price = open_prices[idx + 1]
        exit_price = close_prices[idx + horizon]
        if (not np.isfinite(entry_price) or not np.isfinite(exit_price)
                or entry_price <= 0 or exit_price <= 0):
            continue
        gross = exit_price / entry_price - 1
        net = net_round_trip_return(direction, gross, fee, slippage)
        trades.append({
            "index": int(idx), "entry_index": int(idx + 1),
            "exit_index": int(idx + horizon), "direction": direction,
            "entry_price": float(entry_price), "exit_price": float(exit_price),
            "net_return": float(net),
        })
        next_entry_index = idx + horizon
    if not trades:
        return {
            "trades": 0, "win_rate": 0.0, "net_return": 0.0,
            "profit_factor": 0.0, "max_drawdown": 0.0,
            "execution_model": "next_bar_open_to_horizon_close",
        }
    returns = np.asarray([item["net_return"] for item in trades], dtype=float)
    equity = np.cumprod(1 + returns)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    drawdown = equity / peaks - 1
    gains, losses = returns[returns > 0].sum(), -returns[returns < 0].sum()
    return {
        "trades": int(len(returns)), "win_rate": float((returns > 0).mean()),
        "net_return": float(equity[-1] - 1),
        "profit_factor": float(gains / losses) if losses > 0 else (999.0 if gains > 0 else 0.0),
        "max_drawdown": float(abs(drawdown.min())),
        "execution_model": "next_bar_open_to_horizon_close",
    }



def _feature_variant_columns(feature_names: list[str]) -> dict[str, list[str]]:
    """Pre-register comparable 15m feature sets without using outcome data."""
    mtf = {
        interval: [name for name in feature_names if name.startswith(f"mtf_{interval}_")]
        for interval in ("1m", "5m", "1H", "4H", "1D", "1W")
    }
    derived_or_news = (
        "news_", "technical_score", "mathematical_score", "news_score",
        "fusion_score", "fusion_agreement", "fusion_confidence",
    )
    base = [
        name for name in feature_names
        if not name.startswith("mtf_")
        and not any(name.startswith(prefix) for prefix in derived_or_news)
    ]
    variants = {"base_15m": base}
    groups = {
        "fast_context": ("1m", "5m"),
        "intraday_context": ("1H", "4H"),
        "slow_context": ("1D", "1W"),
    }
    for variant, intervals in groups.items():
        additions = [name for interval in intervals for name in mtf[interval]]
        if additions:
            variants[variant] = base + additions
    variants["full_context"] = list(feature_names)
    return variants


def _run_feature_variant_comparison(
    features: pd.DataFrame, y: np.ndarray, opens: np.ndarray, closes: np.ndarray,
    train_end: int, seq_len: int, horizon: int, cfg: dict,
    fee: float, slippage: float,
) -> dict:
    """Retrain fixed, pre-registered feature variants on identical folds."""
    feature_names = list(features.columns)
    variants = _feature_variant_columns(feature_names)
    results = {}
    for variant, columns in variants.items():
        if not columns:
            results[variant] = {"status": "skipped_no_features", "feature_count": 0}
            continue
        matrix = features.loc[:, columns].to_numpy(dtype=np.float32)
        result = _run_walk_forward_research(
            matrix, y, opens, closes, train_end, seq_len, horizon, cfg,
            fee, slippage, columns,
        )
        result["feature_count"] = len(columns)
        result["feature_names"] = columns
        result["timeframe_groups"] = (
            ["1m", "5m"] if variant == "fast_context" else
            ["1H", "4H"] if variant == "intraday_context" else
            ["1D", "1W"] if variant == "slow_context" else
            (["all_available"] if variant == "full_context" else [])
        )
        result["threshold"] = float(cfg["evaluation"]["probability_threshold"])
        results[variant] = result
    return {
        "status": "completed" if results.get("full_context", {}).get("fold_count", 0) >= 2 else "incomplete",
        "purpose": "pre_registered_feature_group_retraining_comparison",
        "holdout_access": False,
        "threshold_policy": "fixed_config_threshold_no_variant_or_fold_optimization",
        "scaler_policy": "fit_separately_on_each_fold_training_era",
        "variants": results,
        "interpretation_policy": "Compare fold-by-fold after-cost paper metrics; do not select by accuracy or a single profitable fold.",
    }


def _run_model_complexity_comparison(
    features: pd.DataFrame, y: np.ndarray, opens: np.ndarray, closes: np.ndarray,
    train_end: int, seq_len: int, horizon: int, cfg: dict,
    fee: float, slippage: float,
) -> dict:
    """Compare a compact regularized GRU with a fixed regularized linear baseline."""
    variants = {
        "reference_gru_64": {
            "hidden_size": int(cfg["training"]["hidden_size"]),
            "model_dropout": float(cfg["training"].get("model_dropout", 0.2)),
            "weight_decay": float(cfg["training"].get("weight_decay", 0.01)),
        },
        "compact_gru_16": {
            "hidden_size": 16, "model_dropout": 0.35, "weight_decay": 0.05,
        },
    }
    results = {}
    base_columns = _feature_variant_columns(list(features.columns))["base_15m"]
    base_features = features.loc[:, base_columns]
    for name, settings in variants.items():
        variant_cfg = json.loads(json.dumps(cfg))
        variant_cfg["training"].update(settings)
        # Keep the linear comparator identical across GRU variants.
        variant_cfg["training"]["logistic_c"] = 0.1
        matrix = base_features.to_numpy(dtype=np.float32)
        result = _run_walk_forward_research(
            matrix, y, opens, closes, train_end, seq_len, horizon, variant_cfg,
            fee, slippage, base_columns,
        )
        result["feature_count"] = len(base_columns)
        result["feature_names"] = base_columns
        result["model_settings"] = settings
        results[name] = result
    return {
        "status": "completed" if all(item.get("fold_count", 0) >= 2 for item in results.values()) else "incomplete",
        "purpose": "pre_registered_15m_only_model_complexity_comparison",
        "features": "base_15m_only",
        "threshold_policy": "fixed_config_threshold_no_variant_or_fold_optimization",
        "threshold": float(cfg["evaluation"]["probability_threshold"]),
        "scaler_policy": "fit_separately_on_each_fold_training_era",
        "holdout_access": False,
        "linear_baseline": "same_logistic_C_0.1_in_each_variant",
        "variants": results,
        "interpretation_policy": "Compare after-cost paper metrics fold-by-fold; no winner selection from one fold and no Champion promotion.",
    }


def _run_walk_forward_research(x_raw: np.ndarray, y: np.ndarray, opens: np.ndarray, closes: np.ndarray,
                               train_end: int, seq_len: int, horizon: int,
                               cfg: dict, fee: float, slippage: float,
                               feature_names: list[str]) -> dict:
    """Compare fold-local models with nested, purged epoch selection.

    Each outer validation fold is evaluated only after epoch selection on a
    separate chronological inner validation segment. The GRU is then refit on
    every eligible outer-training target for the selected fixed epoch count.
    """
    eligible = np.flatnonzero(np.isfinite(y))
    folds = _build_walk_forward_folds(
        eligible, train_end, seq_len, horizon,
        n_splits=int(cfg["training"].get("walk_forward_splits", 3)),
        min_train_fraction=float(cfg["training"].get("walk_forward_min_train_fraction", 0.5)),
    )
    results = []
    for fold in folds:
        train_targets = fold["train_targets"]
        validation_targets = fold["validation_targets"]
        fold_start, fold_end = int(fold["validation_start"]), int(fold["validation_end"])
        scaler_end = int(fold_start - horizon)
        scaler = StandardScaler().fit(x_raw[:scaler_end])
        x_scaled = scaler.transform(x_raw).astype(np.float32)
        train_sequences = np.stack([x_scaled[i-seq_len+1:i+1] for i in train_targets])
        validation_sequences = np.stack([x_scaled[i-seq_len+1:i+1] for i in validation_targets])
        train_labels = y[train_targets].astype(np.int64)
        validation_labels = y[validation_targets].astype(np.int64)

        counts = np.bincount(train_labels, minlength=2).astype(float)
        weights = counts.sum() / np.maximum(counts, 1)
        weights = weights / weights.mean()
        baseline = LogisticRegression(
            C=float(cfg["training"].get("logistic_c", 1.0)),
            max_iter=500, class_weight={0: float(weights[0]), 1: float(weights[1])},
            random_state=int(cfg["training"]["seed"]),
        )
        baseline.fit(x_scaled[train_targets, :], train_labels)
        baseline_prob = _correct_class_weighted_probabilities(
            baseline.predict_proba(x_scaled[validation_targets, :])[:, 1], weights
        )

        # Chronological inner split: purge labels whose forward horizon reaches
        # the inner validation era. Its scaler cannot see inner validation rows.
        inner_fraction = float(cfg["training"].get("walk_forward_inner_validation_fraction", 0.2))
        if not 0.1 <= inner_fraction <= 0.4:
            raise ValueError("walk_forward_inner_validation_fraction must be between 0.1 and 0.4")
        inner_pos = max(1, min(len(train_targets) - 1,
                               int(len(train_targets) * (1.0 - inner_fraction))))
        inner_start = int(train_targets[inner_pos])
        inner_train_targets = train_targets[train_targets < inner_start - horizon]
        inner_validation_targets = train_targets[train_targets >= inner_start]
        if (len(inner_train_targets) < 20 or len(inner_validation_targets) < 10
                or np.unique(y[inner_train_targets]).size < 2
                or np.unique(y[inner_validation_targets]).size < 2):
            raise RuntimeError(
                f"Walk-forward fold {fold['fold']} lacks enough class-balanced "
                "targets for purged inner epoch selection"
            )

        inner_scaler_end = int(inner_start - horizon)
        inner_scaler = StandardScaler().fit(x_raw[:inner_scaler_end])
        inner_scaled = inner_scaler.transform(x_raw).astype(np.float32)
        inner_train_x = torch.from_numpy(np.stack([
            inner_scaled[i-seq_len+1:i+1] for i in inner_train_targets
        ]))
        inner_train_y = torch.from_numpy(y[inner_train_targets].astype(np.int64))
        inner_validation_x = torch.from_numpy(np.stack([
            inner_scaled[i-seq_len+1:i+1] for i in inner_validation_targets
        ]))
        inner_validation_y = torch.from_numpy(y[inner_validation_targets].astype(np.int64))
        inner_counts = np.bincount(inner_train_y.numpy(), minlength=2).astype(float)
        inner_weights = inner_counts.sum() / np.maximum(inner_counts, 1)
        inner_weights = inner_weights / inner_weights.mean()
        inner_criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(inner_weights, dtype=torch.float32)
        )
        _seed_everything(int(cfg["training"]["seed"]) + int(fold["fold"]))
        inner_model = GRAMGRU(
            x_raw.shape[1], int(cfg["training"]["hidden_size"]),
            dropout=float(cfg["training"].get("model_dropout", 0.2)),
        )
        inner_optimizer = torch.optim.AdamW(
            inner_model.parameters(), lr=float(cfg["training"]["learning_rate"]),
            weight_decay=float(cfg["training"].get("weight_decay", 0.01)),
        )
        inner_loader = DataLoader(
            TensorDataset(inner_train_x, inner_train_y),
            batch_size=int(cfg["training"]["batch_size"]), shuffle=True,
        )
        best_inner_loss, stale, best_epoch = float("inf"), 0, 0
        patience = int(cfg["training"]["patience"])
        for epoch in range(int(cfg["training"]["epochs"])):
            inner_model.train()
            for batch_x, batch_y in inner_loader:
                inner_optimizer.zero_grad(set_to_none=True)
                loss = inner_criterion(inner_model(batch_x), batch_y)
                loss.backward()
                nn.utils.clip_grad_norm_(inner_model.parameters(), 1.0)
                inner_optimizer.step()
            inner_model.eval()
            with torch.no_grad():
                inner_loss = float(inner_criterion(
                    inner_model(inner_validation_x), inner_validation_y
                ))
            if inner_loss < best_inner_loss - 1e-5:
                best_inner_loss, stale, best_epoch = inner_loss, 0, epoch + 1
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_epoch < 1:
            raise RuntimeError(f"Walk-forward fold {fold['fold']} produced no inner checkpoint")

        # Refit from a fresh initialization on all outer-training targets for
        # the selected epoch count. Outer validation is not used for stopping.
        _seed_everything(int(cfg["training"]["seed"]) + int(fold["fold"]) + 10000)
        model = GRAMGRU(
            x_scaled.shape[1], int(cfg["training"]["hidden_size"]),
            dropout=float(cfg["training"].get("model_dropout", 0.2)),
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(cfg["training"]["learning_rate"]),
            weight_decay=float(cfg["training"].get("weight_decay", 0.01)),
        )
        loader = DataLoader(
            TensorDataset(torch.from_numpy(train_sequences), torch.from_numpy(train_labels)),
            batch_size=int(cfg["training"]["batch_size"]), shuffle=True,
        )
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
        for _ in range(best_epoch):
            model.train()
            for batch_x, batch_y in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(batch_x), batch_y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        model.eval()
        validation_x = torch.from_numpy(validation_sequences)
        validation_y = torch.from_numpy(validation_labels)
        with torch.no_grad():
            train_loss_at_best = float(criterion(model(torch.from_numpy(train_sequences)),
                                                 torch.from_numpy(train_labels)))
            outer_validation_loss = float(criterion(model(validation_x), validation_y))
            gru_prob = torch.softmax(model(validation_x), dim=1)[:, 1].numpy()
        ablation = _feature_ablation_diagnostics(
            model, validation_x, validation_y, list(feature_names), criterion
        )
        gru_prob = _correct_class_weighted_probabilities(gru_prob, weights)

        inference_indices = _inference_indices(
            fold_start, fold_end + horizon, horizon, seq_len
        )
        inference_sequences = np.stack([
            x_scaled[i-seq_len+1:i+1] for i in inference_indices
        ])
        with torch.no_grad():
            gru_inference_prob = torch.softmax(
                model(torch.from_numpy(inference_sequences)), dim=1
            )[:, 1].numpy()
        gru_inference_prob = _correct_class_weighted_probabilities(gru_inference_prob, weights)
        baseline_inference_prob = _correct_class_weighted_probabilities(
            baseline.predict_proba(x_scaled[inference_indices, :])[:, 1], weights
        )
        fold_frame = pd.DataFrame({"open": opens, "close": closes})
        results.append({
            "fold": int(fold["fold"]), "train_targets": int(len(train_targets)),
            "validation_targets": int(len(validation_targets)),
            "train_target_end": int(train_targets.max()), "validation_start": fold_start,
            "validation_end_exclusive": fold_end, "scaler_fit_end_exclusive": scaler_end,
            "best_epoch": best_epoch, "best_validation_loss": best_inner_loss,
            "epoch_selection_method": "purged_chronological_inner_validation_then_outer_train_refit",
            "epoch_selection_train_targets": int(len(inner_train_targets)),
            "epoch_selection_validation_targets": int(len(inner_validation_targets)),
            "epoch_selection_validation_start": inner_start,
            "outer_validation_used_for_early_stopping": False,
            "train_loss_at_best_epoch": train_loss_at_best,
            "validation_loss_at_best_epoch": outer_validation_loss,
            "generalization_gap_at_best_epoch": outer_validation_loss - train_loss_at_best,
            "multi_timeframe_ablation": ablation,
            "gru": {
                "classification": classification_metrics(validation_labels, gru_prob),
                "paper_fixed_threshold": _paper_metrics(
                    fold_frame, inference_indices, gru_inference_prob,
                    float(cfg["evaluation"]["probability_threshold"]), fee, slippage, horizon),
            },
            "logistic_baseline": {
                "classification": classification_metrics(validation_labels, baseline_prob),
                "paper_fixed_threshold": _paper_metrics(
                    fold_frame, inference_indices, baseline_inference_prob,
                    float(cfg["evaluation"]["probability_threshold"]), fee, slippage, horizon),
            },
        })
    return {
        "status": "completed" if len(results) >= 2 else "insufficient_folds",
        "purpose": "nested_internal_training_diagnostics_only",
        "threshold_policy": "fixed_config_threshold_no_fold_optimization",
        "scaler_policy": "inner_and_outer_scalers_fit_only_on_their_training_eras",
        "fold_count": len(results), "folds": results, "champion_activated": False,
    }


def _select_validation_threshold(frame: pd.DataFrame, indices: np.ndarray,
                                 probabilities: np.ndarray, fee: float,
                                 slippage: float, horizon: int,
                                 minimum_trades: int = 30) -> dict:
    """Select a trading threshold using validation data only; fail closed."""
    candidates = sorted({0.52, 0.55, 0.58, 0.60, 0.63, 0.66, 0.70, 0.75})
    results = []
    for threshold in candidates:
        metrics = _paper_metrics(frame, indices, probabilities, threshold,
                                 fee, slippage, horizon)
        results.append({"threshold": threshold, **metrics})
    eligible = [item for item in results
                if item["trades"] >= minimum_trades
                and item["net_return"] > 0
                and item["profit_factor"] > 1.0
                and item["max_drawdown"] <= 0.15]
    if not eligible:
        return {
            "status": "blocked",
            "selected_threshold": None,
            "minimum_trades": minimum_trades,
            "requirements": {"net_return_gt": 0.0, "profit_factor_gt": 1.0,
                             "max_drawdown_lte": 0.15},
            "candidates": results,
            "reason": "No validation threshold passed all risk and profitability gates",
        }
    best = max(eligible, key=lambda item: (item["net_return"], item["profit_factor"],
                                           -item["max_drawdown"]))
    return {
        "status": "validation_passed",
        "selected_threshold": best["threshold"],
        "minimum_trades": minimum_trades,
        "requirements": {"net_return_gt": 0.0, "profit_factor_gt": 1.0,
                         "max_drawdown_lte": 0.15},
        "selected_validation_metrics": best,
        "candidates": results,
        "reason": "Threshold selected on validation only; test was not used for selection",
    }


def _evaluate_walk_forward_robustness(walk_forward: dict | None,
                                      minimum_folds: int = 3,
                                      minimum_passing_folds: int = 2,
                                      minimum_trades: int = 30) -> dict:
    """Require repeatable after-cost performance across chronological outer folds."""
    folds = (walk_forward or {}).get("folds", [])
    results = []
    for fold in folds:
        metrics = fold.get("gru", {}).get("paper_fixed_threshold", {})
        passed = (
            metrics.get("trades", 0) >= minimum_trades
            and metrics.get("net_return", 0.0) > 0.0
            and metrics.get("profit_factor", 0.0) > 1.0
            and metrics.get("max_drawdown", 1.0) <= 0.15
        )
        results.append({
            "fold": fold.get("fold"),
            "trades": metrics.get("trades", 0),
            "net_return": metrics.get("net_return", 0.0),
            "profit_factor": metrics.get("profit_factor", 0.0),
            "max_drawdown": metrics.get("max_drawdown", 1.0),
            "passed": bool(passed),
        })
    passing = sum(item["passed"] for item in results)
    enough_folds = len(results) >= minimum_folds
    passed = enough_folds and passing >= minimum_passing_folds
    return {
        "status": "passed" if passed else ("blocked" if enough_folds else "insufficient_folds"),
        "fold_count": len(results),
        "passing_folds": passing,
        "minimum_folds": minimum_folds,
        "minimum_passing_folds": minimum_passing_folds,
        "requirements": {
            "minimum_trades_per_passing_fold": minimum_trades,
            "net_return_gt": 0.0,
            "profit_factor_gt": 1.0,
            "max_drawdown_lte": 0.15,
        },
        "folds": results,
        "interpretation": "Fixed-threshold outer-fold robustness gate; no threshold or fold-specific optimization.",
    }


def _evaluate_candidate_gate(validation_selection: dict, test_metrics: dict | None,
                             minimum_trades: int = 30,
                             holdout_consumed: bool = False,
                             walk_forward: dict | None = None) -> dict:
    """Require walk-forward robustness before any one-time holdout can authorize review."""
    requirements = {"minimum_trades": minimum_trades, "net_return_gt": 0.0,
                    "profit_factor_gt": 1.0, "max_drawdown_lte": 0.15,
                    "walk_forward_minimum_folds": 3,
                    "walk_forward_minimum_passing_folds": 2}
    robustness = _evaluate_walk_forward_robustness(walk_forward, minimum_trades=minimum_trades)
    if holdout_consumed:
        return {"status": "blocked_consumed_holdout", "requirements": requirements,
                "walk_forward_robustness": robustness,
                "reason": "Historical holdout was already reviewed; use prospective paper-forward evidence instead"}
    if validation_selection.get("selected_threshold") is None:
        return {"status": "blocked_validation", "requirements": requirements,
                "walk_forward_robustness": robustness,
                "reason": "Validation did not produce an eligible threshold"}
    if robustness["status"] != "passed":
        return {"status": "blocked_walk_forward_robustness", "requirements": requirements,
                "walk_forward_robustness": robustness,
                "reason": "At least two of three chronological outer folds must pass the after-cost robustness requirements"}
    passed = (test_metrics is not None
              and test_metrics.get("trades", 0) >= minimum_trades
              and test_metrics.get("net_return", 0.0) > 0.0
              and test_metrics.get("profit_factor", 0.0) > 1.0
              and test_metrics.get("max_drawdown", 1.0) <= 0.15)
    if not passed:
        return {"status": "blocked_independent_test", "requirements": requirements,
                "walk_forward_robustness": robustness,
                "reason": "Independent holdout failed; do not tune against or reuse this test set"}
    return {"status": "eligible_for_paper_forward_review", "requirements": requirements,
            "walk_forward_robustness": robustness,
            "reason": "Walk-forward, validation, and one-time independent holdout gates passed; prospective paper-forward review required"}


def _validate_candles(frame: pd.DataFrame) -> None:
    """Reject malformed or discontinuous 15m candles before building sequences."""
    values = frame[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Candle data contains non-finite OHLCV values")
    if (values[:, :4] <= 0).any() or (values[:, 4] < 0).any():
        raise ValueError("OHLC prices must be positive and volume cannot be negative")
    open_, high, low, close, _volume = values.T
    if ((high < np.maximum.reduce([open_, close, low])) |
            (low > np.minimum.reduce([open_, close, high]))).any():
        raise ValueError("Candle OHLC values are internally inconsistent")
    times = pd.to_datetime(frame["open_time"], utc=True, errors="coerce")
    if times.isna().any():
        raise ValueError("Candle timestamps contain invalid values")
    if times.duplicated().any():
        raise ValueError("Candle history contains duplicate timestamps")
    if len(times) > 1 and not (times.diff().dropna() == pd.Timedelta(minutes=15)).all():
        raise ValueError("Candle history must be continuous at the 15m interval")




def _export_compact_candidate(
    features: pd.DataFrame, y: np.ndarray, times: np.ndarray,
    val_end: int, seq_len: int, horizon: int, cfg: dict,
    complexity_comparison: dict, output_dir: Path,
) -> dict:
    """Refit a dedicated compact base_15m model without touching retired holdout."""
    import hashlib

    compact = complexity_comparison.get("variants", {}).get("compact_gru_16", {})
    fold_epochs = [
        int(fold["best_epoch"]) for fold in compact.get("folds", [])
        if int(fold.get("best_epoch", 0)) > 0
    ]
    if compact.get("fold_count", 0) < 2 or len(fold_epochs) < 2:
        raise RuntimeError("Compact GRU export requires at least two completed walk-forward folds")
    fixed_epochs = max(1, int(np.median(np.asarray(fold_epochs, dtype=int))))

    base_columns = _feature_variant_columns(list(features.columns))["base_15m"]
    if not base_columns:
        raise RuntimeError("Compact GRU export has no base_15m features")
    x_raw = features.loc[:, base_columns].to_numpy(dtype=np.float32)
    eligible = np.flatnonzero(np.isfinite(y))
    targets = eligible[(eligible >= seq_len - 1) & (eligible < val_end - horizon)]
    if len(targets) < 100:
        raise RuntimeError("Compact GRU export has too few pre-holdout labeled targets")

    # The scaler sees only causal feature rows before the holdout boundary.
    scaler = StandardScaler().fit(x_raw[:val_end])
    x_scaled = scaler.transform(x_raw).astype(np.float32)
    sequences = np.stack([x_scaled[i-seq_len+1:i+1] for i in targets])
    labels = y[targets].astype(np.int64)
    counts = np.bincount(labels, minlength=2).astype(float)
    if (counts == 0).any():
        raise RuntimeError("Compact GRU export requires both classes in pre-holdout labels")
    class_weights = counts.sum() / counts
    class_weights = class_weights / class_weights.mean()

    settings = {"hidden_size": 16, "model_dropout": 0.35, "weight_decay": 0.05}
    _seed_everything(int(cfg["training"]["seed"]) + 1600)
    model = GRAMGRU(
        x_scaled.shape[1], settings["hidden_size"],
        dropout=settings["model_dropout"],
    )
    loader = DataLoader(
        TensorDataset(torch.from_numpy(sequences), torch.from_numpy(labels)),
        batch_size=int(cfg["training"]["batch_size"]), shuffle=True,
    )
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["training"]["learning_rate"]),
        weight_decay=settings["weight_decay"],
    )
    for _ in range(fixed_epochs):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    model.eval()
    state = model.state_dict()

    def tensor_values(name: str) -> list[float]:
        return state[name].detach().cpu().to(torch.float64).numpy().reshape(-1).tolist()

    source_hasher = hashlib.sha256()
    source_hasher.update(json.dumps({
        "feature_names": base_columns,
        "times": times[:val_end].tolist(),
        "target_indices": targets.tolist(),
    }, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    source_hasher.update(np.ascontiguousarray(x_raw[:val_end]).tobytes())
    source_hasher.update(np.ascontiguousarray(y[targets]).tobytes())
    source_digest = source_hasher.hexdigest()
    candidate = {
        "format": "neurogram.compact-gru16.v1",
        "symbol": "GRAMUSDT",
        "interval": "15m",
        "paper_only": True,
        "architecture": {
            "type": "torch.nn.GRU",
            "num_layers": 1,
            "bidirectional": False,
            "batch_first": True,
            "input_size": int(x_scaled.shape[1]),
            "hidden_size": 16,
            "gate_order": ["reset", "update", "new"],
            "dropout_eval": 0.0,
        },
        "sequence_length": int(seq_len),
        "horizon_bars": int(horizon),
        "feature_names": base_columns,
        "scaler": {
            "mean": scaler.mean_.astype(float).tolist(),
            "scale": scaler.scale_.astype(float).tolist(),
        },
        "class_weights": class_weights.astype(float).tolist(),
        "probability_correction": "inverse_class_weight_prior_correction",
        "observation_threshold": float(cfg["evaluation"]["probability_threshold"]),
        "threshold_is_validated": False,
        "threshold_scope": "fixed_config_threshold_not_selected_for_compact_candidate",
        "threshold_transfer_policy": "never_inherit_full_context_validation_threshold",
        "training": {
            "method": "pre_registered_compact_gru16_base_15m_refit",
            "fixed_epochs": fixed_epochs,
            "epoch_policy": "median_best_epoch_from_compact_gru16_walk_forward_folds",
            "fold_best_epochs": fold_epochs,
            "target_count": int(len(targets)),
            "target_start_index": int(targets.min()),
            "target_end_index": int(targets.max()),
            "input_data_end_index_exclusive": int(val_end),
            "input_data_cutoff": str(times[val_end - 1]),
            "last_labeled_target_time": str(times[targets.max()]),
            "historical_holdout_used": False,
            "optimizer": "AdamW",
            "learning_rate": float(cfg["training"]["learning_rate"]),
            "weight_decay": settings["weight_decay"],
            "dropout": settings["model_dropout"],
            "seed": int(cfg["training"]["seed"]) + 1600,
        },
        "source_data_sha256": source_digest,
        "source_data_scope": "pre_holdout_feature_rows_and_eligible_labels_only",
        "code_sha": __import__("os").environ.get("GITHUB_SHA"),
        "weights": {
            "weight_ih_l0": tensor_values("gru.weight_ih_l0"),
            "weight_hh_l0": tensor_values("gru.weight_hh_l0"),
            "bias_ih_l0": tensor_values("gru.bias_ih_l0"),
            "bias_hh_l0": tensor_values("gru.bias_hh_l0"),
            "head_weight": tensor_values("head.weight"),
            "head_bias": tensor_values("head.bias"),
        },
        "activation_state": "candidate_export_only_parity_not_yet_verified",
        "forecast_creation_enabled": False,
        "real_orders_enabled": False,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "compact_gru16_candidate.json"
    artifact_path.write_text(json.dumps(candidate, indent=2), encoding="utf-8")
    artifact_digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    return {
        "status": "exported_candidate_not_activated",
        "artifact_sha256": artifact_digest,
        "artifact": artifact_path.name,
        "feature_count": len(base_columns),
        "feature_names": base_columns,
        "sequence_length": int(seq_len),
        "hidden_size": 16,
        "fixed_epochs": fixed_epochs,
        "fold_best_epochs": fold_epochs,
        "training_targets": int(len(targets)),
        "training_cutoff": str(times[val_end - 1]),
        "historical_holdout_used": False,
        "threshold_is_validated": False,
        "threshold_scope": "fixed_config_threshold_not_selected_for_compact_candidate",
        "threshold_transfer_policy": "never_inherit_full_context_validation_threshold",
        "source_data_sha256": source_digest,
        "forecast_creation_enabled": False,
        "real_orders_enabled": False,
    }


def train_experiment(candles_path: str = "data/gramusdt_15m.csv",
                     config_path: str = "configs/default.yaml",
                     output_dir: str = "artifacts/current",
                     news_events=None, multi_timeframe_candles=None) -> dict:
    """Train with chronological, purged splits; holdout is evaluated exactly once."""
    import yaml

    with Path(config_path).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if cfg["market"]["symbol"] != "GRAMUSDT" or cfg["market"]["interval"] != "15m":
        raise ValueError("NEUROGRAM training is locked to GRAMUSDT 15m")
    if cfg["evaluation"]["paper_only"] is not True:
        raise ValueError("Real trading is disabled")

    frame = pd.read_csv(candles_path, parse_dates=["open_time"])
    required = {"open_time", "open", "high", "low", "close", "volume"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Candle file missing columns: {sorted(required - set(frame.columns))}")
    frame = frame.sort_values("open_time").reset_index(drop=True)
    if len(frame) < 1000:
        raise ValueError("At least 1,000 candles are required before training")
    _validate_candles(frame)

    # A caller may provide point-in-time news records; an absent feed remains neutral.
    features = build_fusion_features(frame, news_events or [])
    if multi_timeframe_candles:
        mtf = build_multi_timeframe_features(frame, multi_timeframe_candles)
        features = pd.concat([features, mtf], axis=1)
    features = features.replace([np.inf, -np.inf], np.nan).ffill()
    labels = make_labels(
        frame,
        int(cfg["labels"]["horizon_bars"]),
        float(cfg["labels"]["neutral_band"]),
        float(cfg["evaluation"]["fee_rate_per_side"]),
        float(cfg["evaluation"]["slippage_rate_per_side"]),
        float(cfg["labels"].get("min_net_edge", 0.0)),
    )
    feature_valid = features.notna().all(axis=1)
    if not feature_valid.any():
        raise ValueError("No valid feature rows were produced")
    first_valid = int(np.flatnonzero(feature_valid.to_numpy())[0])
    # Feature warm-up is a prefix. Keep every subsequent candle, including neutral-label
    # bars, so sequence windows remain contiguous in real 15m time.
    features = features.iloc[first_valid:].reset_index(drop=True)
    labels = labels.iloc[first_valid:].reset_index(drop=True)
    frame = frame.iloc[first_valid:].reset_index(drop=True)
    x_raw = features.to_numpy(dtype=np.float32)
    y = labels.to_numpy(dtype=np.float32)
    opens = frame["open"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    times = frame["open_time"].astype(str).to_numpy()

    n = len(x_raw)
    seq_len = int(cfg["training"]["sequence_length"])
    horizon = int(cfg["labels"]["horizon_bars"])
    train_end = int(n * float(cfg["training"]["train_fraction"]))
    val_end = int(n * (float(cfg["training"]["train_fraction"]) +
                       float(cfg["training"]["validation_fraction"])))
    # Neutral labels are skipped only as targets, never removed from input sequences.
    eligible = np.flatnonzero(np.isfinite(y))
    train_targets = eligible[(eligible >= seq_len - 1) & (eligible < train_end - horizon)]
    val_targets = eligible[(eligible >= train_end) & (eligible < val_end - horizon)]
    test_targets = eligible[(eligible >= val_end) & (eligible < n - horizon)]
    feature_variant_comparison = _run_feature_variant_comparison(
        features, y, opens, closes, train_end, seq_len, horizon, cfg,
        float(cfg["evaluation"]["fee_rate_per_side"]),
        float(cfg["evaluation"]["slippage_rate_per_side"]),
    )
    model_complexity_comparison = _run_model_complexity_comparison(
        features, y, opens, closes, train_end, seq_len, horizon, cfg,
        float(cfg["evaluation"]["fee_rate_per_side"]),
        float(cfg["evaluation"]["slippage_rate_per_side"]),
    )
    compact_candidate_export = _export_compact_candidate(
        features, y, times, val_end, seq_len, horizon, cfg,
        model_complexity_comparison, Path(output_dir),
    )
    # Keep the legacy walk_forward field stable for existing report consumers.
    walk_forward = feature_variant_comparison["variants"].get(
        "full_context", {"status": "missing_full_context", "fold_count": 0, "folds": []}
    )
    # Trading decisions must be simulated on every bar, not only bars whose future
    # return later produced a non-neutral training label. Keep each horizon inside
    # its chronological split so no outcome crosses a split boundary.
    val_inference_indices = _inference_indices(train_end, val_end, horizon, seq_len)
    test_inference_indices = _inference_indices(val_end, n, horizon, seq_len)
    if min(len(train_targets), len(val_targets), len(test_targets),
           len(val_inference_indices), len(test_inference_indices)) == 0:
        raise ValueError("Not enough labeled data for purged train/validation/test splits")

    scaler = StandardScaler()
    scaler.fit(x_raw[:train_end])
    x_scaled = scaler.transform(x_raw).astype(np.float32)

    def make_sequences(targets: np.ndarray):
        sequences = np.stack([x_scaled[i-seq_len+1:i+1] for i in targets])
        return (torch.from_numpy(sequences),
                torch.from_numpy(y[targets].astype(np.int64)))

    def make_prediction_sequences(indices: np.ndarray):
        sequences = np.stack([x_scaled[i-seq_len+1:i+1] for i in indices])
        return torch.from_numpy(sequences)

    seed = int(cfg["training"]["seed"])
    _seed_everything(seed)
    train_x, train_y = make_sequences(train_targets)
    val_x, val_y = make_sequences(val_targets)
    val_inference_x = make_prediction_sequences(val_inference_indices)
    holdout_consumed = bool(cfg["evaluation"].get("historical_holdout_consumed", False))
    test_inference_x = (None if holdout_consumed else
                        make_prediction_sequences(test_inference_indices))
    train_loader = DataLoader(TensorDataset(train_x, train_y),
                              batch_size=int(cfg["training"]["batch_size"]), shuffle=True)
    model = GRAMGRU(
        x_scaled.shape[1], int(cfg["training"]["hidden_size"]),
        dropout=float(cfg["training"].get("model_dropout", 0.2)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"].get("weight_decay", 0.01)),
    )
    counts = np.bincount(y[train_targets].astype(np.int64), minlength=2).astype(float)
    weights = counts.sum() / np.maximum(counts, 1)
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

    best_loss, best_state, stale = float("inf"), None, 0
    history = []
    patience = int(cfg["training"]["patience"])
    for epoch in range(int(cfg["training"]["epochs"])):
        model.train()
        train_losses = []
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(val_x), val_y))
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(train_losses)),
                        "validation_loss": val_loss})
        if val_loss < best_loss - 1e-5:
            best_loss, stale = val_loss, 0
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_prob = torch.softmax(model(val_inference_x), dim=1)[:, 1].numpy()
        test_prob = (None if holdout_consumed else
                     torch.softmax(model(test_inference_x), dim=1)[:, 1].numpy())
    # The loss uses inverse-frequency class weights. Correct their induced prior
    # shift before interpreting probabilities or selecting a validation threshold.
    val_prob = _correct_class_weighted_probabilities(val_prob, weights)
    if test_prob is not None:
        test_prob = _correct_class_weighted_probabilities(test_prob, weights)

    # Classification scores remain defined only where a non-neutral label exists;
    # strategy metrics below use all decision bars, including neutral outcomes.
    val_labeled_mask = np.isfinite(y[val_inference_indices])
    test_labeled_mask = (None if holdout_consumed else
                         np.isfinite(y[test_inference_indices]))

    fee = float(cfg["evaluation"]["fee_rate_per_side"])
    slippage = float(cfg["evaluation"]["slippage_rate_per_side"])
    close_frame = pd.DataFrame({"open": opens, "close": closes})
    threshold_selection = _select_validation_threshold(
        close_frame, val_inference_indices, val_prob, fee, slippage, horizon)
    # This threshold belongs only to the reference GRU trained on the complete
    # fusion + multi-timeframe feature matrix. It must never be copied to the
    # separately refitted compact 17-feature candidate.
    threshold_selection["model_scope"] = {
        "architecture": "reference_gru",
        "hidden_size": int(cfg["training"]["hidden_size"]),
        "feature_count": int(x_raw.shape[1]),
        "feature_scope": "full_fusion_and_multi_timeframe",
        "transferable_to_compact_candidate": False,
    }
    selected_threshold = threshold_selection["selected_threshold"]
    if selected_threshold is None:
        blocked_metrics = {"trades": 0, "win_rate": 0.0, "net_return": 0.0,
                           "profit_factor": 0.0, "max_drawdown": 0.0,
                           "status": "blocked_no_validation_threshold"}
        validation_paper = blocked_metrics.copy()
    else:
        validation_paper = _paper_metrics(close_frame, val_inference_indices, val_prob,
                                          selected_threshold, fee, slippage, horizon)
    validation = {
        "classification": classification_metrics(y[val_inference_indices][val_labeled_mask],
                                                   val_prob[val_labeled_mask]),
        "paper": validation_paper,
    }
    if holdout_consumed:
        test_paper = {"status": "not_evaluated_consumed",
                      "reason": "Historical holdout is retired and is not re-evaluated"}
        test = test_paper.copy()
    elif selected_threshold is None:
        # Validation did not authorize a threshold, so test data is not evaluated.
        # Do not fabricate a zero-probability classification report as a placeholder.
        test_paper = {"status": "not_evaluated_validation_blocked",
                      "reason": "Validation produced no eligible threshold"}
        test = test_paper.copy()
    else:
        test_paper = _paper_metrics(close_frame, test_inference_indices, test_prob,
                                    selected_threshold, fee, slippage, horizon)
        test = {
            "classification": classification_metrics(y[test_inference_indices][test_labeled_mask],
                                                       test_prob[test_labeled_mask]),
            "paper": test_paper,
        }
    candidate_gate = _evaluate_candidate_gate(
        threshold_selection, None if holdout_consumed else test_paper,
        holdout_consumed=holdout_consumed, walk_forward=walk_forward)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "input_size": int(x_scaled.shape[1]),
                "hidden_size": int(cfg["training"]["hidden_size"])}, out / "model.pt")
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "symbol": "GRAMUSDT", "interval": "15m", "paper_only": True,
        "rows": int(n), "features": list(features.columns), "sequence_length": seq_len,
        "news_event_count": len(news_events or []),
        "fusion_sources": ["technical", "mathematical", "news", "multi_timeframe"],
        "timeframes": sorted((multi_timeframe_candles or {"15m": frame}).keys()),
        "multi_timeframe_feature_count": int(sum(str(name).startswith("mtf_") for name in features.columns)),
        "news_feed_status": "provided" if news_events else "unavailable_neutral",
        "horizon_bars": horizon, "threshold": selected_threshold,
        "threshold_selection": threshold_selection,
        "walk_forward": walk_forward,
        "feature_variant_comparison": feature_variant_comparison,
        "model_complexity_comparison": model_complexity_comparison,
        "compact_candidate_export": compact_candidate_export,
        "candidate_gate": candidate_gate,
        "split_indices": {"train_end": train_end, "validation_end": val_end},
        "sample_counts": {"train_labeled": len(train_targets),
                          "validation_labeled": len(val_targets),
                          "test_labeled": len(test_targets),
                          "validation_inference_bars": len(val_inference_indices),
                          "test_inference_bars": 0 if holdout_consumed else len(test_inference_indices)},
        "scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
        "class_weights": weights.tolist(),
        "probability_correction": "inverse_class_weight_prior_correction",
        "validation": validation, "test": test, "history": history,
        "historical_holdout_status": "consumed_not_evaluated" if holdout_consumed else "available_for_one_time_evaluation",
        "test_time_start": str(times[test_inference_indices[0]]),
        "test_time_end": str(times[test_inference_indices[-1]]),
        "champion_activated": False,
        "note": "Research candidate only. Fusion features are technical + mathematical + point-in-time news; unavailable news is neutral. Historical holdout may be evaluated only once. Once marked consumed, it is not re-evaluated and cannot authorize a candidate; prospective paper-forward evidence is required. No live orders are possible."
    }
    (out / "experiment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
