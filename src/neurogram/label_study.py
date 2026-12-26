"""Isolated Triple-Barrier and cost-aware GRAMUSDT paper research.

This module never connects to an exchange, never inspects or uses the retired final holdout,
and never changes the deployed model or Paper runtime.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .features import build_features


ROUND_TRIP_COST = 2 * (0.0005 + 0.0002)
HORIZON_BARS = 4
ATR_MULTIPLIER = 1.25
PROBABILITY_THRESHOLD = 0.60
UNCERTAINTY_MARGIN_FRACTION = 0.25
COST_STRESS_MULTIPLIERS = (1.0, 1.5, 2.0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_sha256(frame: pd.DataFrame) -> str:
    """Hash only the in-scope pre-holdout frame, never the excluded tail."""
    payload = frame.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_triple_barrier_labels(
    candles: pd.DataFrame,
    atr_pct: pd.Series,
    horizon: int = HORIZON_BARS,
    atr_multiplier: float = ATR_MULTIPLIER,
) -> pd.DataFrame:
    """Label first upper/lower barrier hit after next-open entry; ties are neutral.

    The decision is made after candle t closes. Entry is candle t+1 open.
    Barriers use ATR known at t. Future OHLC is used only to assign the target.
    If both barriers are touched in one candle, ordering is unknowable at 15m
    resolution, so the event is conservatively labelled neutral.
    """
    required = {"open", "high", "low", "close"}
    if not required.issubset(candles.columns):
        raise ValueError(f"missing OHLC columns: {sorted(required - set(candles.columns))}")
    if horizon < 1 or not np.isfinite(atr_multiplier) or atr_multiplier <= 0:
        raise ValueError("horizon and ATR multiplier must be positive")
    n = len(candles)
    labels = np.full(n, np.nan, dtype=float)
    gross_returns = np.full(n, np.nan, dtype=float)
    barrier_pct = np.full(n, np.nan, dtype=float)
    open_ = pd.to_numeric(candles["open"], errors="coerce").to_numpy(float)
    high = pd.to_numeric(candles["high"], errors="coerce").to_numpy(float)
    low = pd.to_numeric(candles["low"], errors="coerce").to_numpy(float)
    close = pd.to_numeric(candles["close"], errors="coerce").to_numpy(float)
    atr = pd.to_numeric(atr_pct, errors="coerce").to_numpy(float)
    if not all(np.isfinite(v).all() for v in (open_, high, low, close)):
        raise ValueError("OHLC values must be finite")
    if (open_ <= 0).any() or (close <= 0).any() or (high <= 0).any() or (low <= 0).any():
        raise ValueError("OHLC prices must be positive")
    if (high < low).any() or (high < np.maximum(open_, close)).any() or (low > np.minimum(open_, close)).any():
        raise ValueError("OHLC candle ranges are inconsistent")

    for i in range(n - horizon):
        entry = open_[i + 1]
        distance = close[i] * atr[i] * atr_multiplier
        if not np.isfinite(distance) or distance <= 0:
            continue
        upper, lower = entry + distance, entry - distance
        barrier_pct[i] = distance / entry
        outcome = 0
        exit_price = close[i + horizon]
        for j in range(i + 1, i + horizon + 1):
            hit_up, hit_down = high[j] >= upper, low[j] <= lower
            if hit_up and hit_down:
                # Intrabar ordering is unknowable at 15m resolution. Keep the
                # neutral training label, but exclude this ambiguous event from
                # executable-return scoring rather than crediting a close price.
                outcome = 0
                exit_price = np.nan
                break
            if hit_up:
                outcome, exit_price = 1, upper
                break
            if hit_down:
                outcome, exit_price = -1, lower
                break
        labels[i] = outcome
        gross_returns[i] = exit_price / entry - 1.0
    return pd.DataFrame(
        {"label": labels, "gross_return": gross_returns, "barrier_pct": barrier_pct},
        index=candles.index,
    )


def _build_baseline_labels(candles: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Fixed-horizon ternary target using next-open entry and close exit."""
    open_ = candles["open"].to_numpy(dtype=float)
    close = candles["close"].to_numpy(dtype=float)
    labels = np.full(len(candles), np.nan, dtype=float)
    returns = np.full(len(candles), np.nan, dtype=float)
    for i in range(len(candles) - horizon):
        gross = close[i + horizon] / open_[i + 1] - 1.0
        returns[i] = gross
        labels[i] = 1 if gross > ROUND_TRIP_COST else (-1 if gross < -ROUND_TRIP_COST else 0)
    return pd.DataFrame({"label": labels, "gross_return": returns}, index=candles.index)


def _paper_metrics(
    indices: np.ndarray,
    probabilities: np.ndarray,
    reward_scale: float,
    threshold: float,
    cost_aware: bool,
    realized_gross_returns: np.ndarray,
    round_trip_cost_fraction: float = ROUND_TRIP_COST,
) -> dict:
    trades = []
    next_entry = 0
    margin = UNCERTAINTY_MARGIN_FRACTION * reward_scale
    for idx, probs in zip(indices, probabilities):
        if idx < next_entry or idx + HORIZON_BARS >= len(realized_gross_returns):
            continue
        if not np.isfinite(realized_gross_returns[idx]):
            continue
        p_down, p_flat, p_up = (float(probs[0]), float(probs[1]), float(probs[2]))
        direction = 1 if p_up >= p_down else -1
        directional_probability = p_up if direction == 1 else p_down
        opposite_probability = p_down if direction == 1 else p_up
        if cost_aware:
            expected_edge = (
                (directional_probability - opposite_probability) * reward_scale
                - round_trip_cost_fraction
                - margin
            )
            take_trade = expected_edge > 0
        else:
            take_trade = directional_probability >= threshold and directional_probability > p_flat
        if not take_trade:
            continue
        gross = direction * float(realized_gross_returns[idx])
        net = gross - round_trip_cost_fraction
        trades.append(float(net))
        next_entry = idx + HORIZON_BARS
    if not trades:
        return {
            "trades": 0, "win_rate": 0.0, "net_return": 0.0,
            "profit_factor": 0.0, "max_drawdown": 0.0,
            "mean_net_return": 0.0,
        }
    values = np.asarray(trades, dtype=float)
    equity = np.cumprod(1.0 + values)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    gains, losses = values[values > 0].sum(), -values[values < 0].sum()
    return {
        "trades": int(len(values)),
        "win_rate": float((values > 0).mean()),
        "net_return": float(equity[-1] - 1.0),
        "profit_factor": float(gains / losses) if losses > 0 else (999.0 if gains > 0 else 0.0),
        "max_drawdown": float(np.max(1.0 - equity / peaks)),
        "mean_net_return": float(values.mean()),
    }


def _folds(train_end: int, n: int, horizon: int) -> list[dict]:
    first = int(train_end * 0.45)
    boundaries = np.linspace(first, train_end, 4, dtype=int)
    result = []
    for k in range(3):
        start, end = int(boundaries[k]), int(boundaries[k + 1])
        train_idx = np.arange(0, max(0, start - horizon), dtype=int)
        validation_idx = np.arange(start, max(start, min(end - horizon, n - horizon - 1)), dtype=int)
        if len(train_idx) >= 500 and len(validation_idx) >= 100:
            result.append({"fold": k + 1, "train_idx": train_idx, "validation_idx": validation_idx,
                           "validation_start": start, "validation_end": end})
    return result


def _fit_fold(
    x: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    validation_idx: np.ndarray,
    train_reward: np.ndarray,
    threshold: float,
) -> dict:
    scaler = StandardScaler().fit(x[train_idx])
    x_train = scaler.transform(x[train_idx])
    x_validation = scaler.transform(x[validation_idx])
    model = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
    model.fit(x_train, y[train_idx].astype(int))
    raw = model.predict_proba(x_validation)
    classes = list(model.classes_)
    probabilities = np.zeros((len(validation_idx), 3), dtype=float)
    for column, label in enumerate((-1, 0, 1)):
        if label in classes:
            probabilities[:, column] = raw[:, classes.index(label)]
    if not np.isfinite(probabilities).all():
        raise ValueError("model produced non-finite class probabilities")
    finite_training_rewards = train_reward[train_idx][np.isfinite(train_reward[train_idx])]
    if len(finite_training_rewards) < 100:
        raise ValueError("training fold has insufficient unambiguous reward observations")
    reward_scale = float(np.median(np.abs(finite_training_rewards)))
    if not np.isfinite(reward_scale) or reward_scale <= 0:
        raise ValueError("training fold has no valid positive reward scale")
    predicted = np.asarray((-1, 0, 1))[probabilities.argmax(axis=1)]
    accuracy = float((predicted == y[validation_idx]).mean())
    cost_sensitivity = {}
    for multiplier in COST_STRESS_MULTIPLIERS:
        cost = ROUND_TRIP_COST * multiplier
        key = f"{multiplier:.1f}x"
        cost_sensitivity[key] = {
            "round_trip_cost_fraction": cost,
            "fixed_threshold": _paper_metrics(
                validation_idx, probabilities, reward_scale, threshold, False,
                train_reward, cost,
            ),
            "cost_aware": _paper_metrics(
                validation_idx, probabilities, reward_scale, threshold, True,
                train_reward, cost,
            ),
        }
    baseline_cost = cost_sensitivity["1.0x"]
    return {
        "classification_accuracy": accuracy,
        "class_distribution": {
            str(label): float(np.mean(y[validation_idx] == label)) for label in (-1, 0, 1)
        },
        "fixed_threshold": baseline_cost["fixed_threshold"],
        "cost_aware": baseline_cost["cost_aware"],
        "cost_sensitivity": cost_sensitivity,
        "training_reward_scale": reward_scale,
        "training_rows": int(len(train_idx)),
        "validation_rows": int(len(validation_idx)),
    }


def run_triple_barrier_cost_study(
    data_path: str,
    output_dir: str = "artifacts/triple-barrier-cost-study",
) -> dict:
    """Compare fixed-horizon vs Triple-Barrier labels and fixed vs cost-aware gates.

    The source is cut to its first 70% before feature/label construction. The
    remaining 30% (validation plus retired holdout) is not inspected.
    """
    path = Path(data_path)
    if not path.is_file():
        raise ValueError("GRAMUSDT candle CSV does not exist")
    frame = pd.read_csv(path, parse_dates=["open_time"])
    required = {"open_time", "open", "high", "low", "close", "volume"}
    if not required.issubset(frame.columns):
        raise ValueError(f"candle CSV missing columns: {sorted(required - set(frame.columns))}")
    if len(frame) < 3000:
        raise ValueError("study requires at least 3,000 GRAMUSDT 15m candles")
    total_rows = len(frame)
    pre_holdout_end = int(total_rows * 0.70)
    # From this point onward, inspect only the permitted first 70% of rows.
    frame = frame.iloc[:pre_holdout_end].reset_index(drop=True)
    if not frame["open_time"].is_monotonic_increasing or frame["open_time"].duplicated().any():
        raise ValueError("pre-holdout candles must be strictly chronological without duplicates")
    delta = pd.to_datetime(frame["open_time"], utc=True).diff().dropna()
    if not (delta == pd.Timedelta(minutes=15)).all():
        raise ValueError("pre-holdout GRAMUSDT candles must be contiguous 15m bars")
    features = build_features(frame).copy()
    volume = pd.to_numeric(frame["volume"], errors="coerce")
    if not np.isfinite(volume.to_numpy(dtype=float)).all() or (volume < 0).any():
        raise ValueError("volume must be finite and non-negative")
    features["volume_change"] = np.log1p(volume).diff()
    features = features.replace([np.inf, -np.inf], np.nan)
    baseline = _build_baseline_labels(frame, HORIZON_BARS)
    triple = build_triple_barrier_labels(frame, features["atr_pct_14"])
    valid_features = features.notna().all(axis=1).to_numpy()
    results = {}
    folds = _folds(len(frame), len(frame), HORIZON_BARS)
    if len(folds) != 3:
        raise ValueError("could not construct three chronological purged folds")

    for name, targets, reward_column in (
        ("fixed_horizon", baseline, "gross_return"),
        ("triple_barrier", triple, "gross_return"),
    ):
        # Neutral double-touch labels remain valid training targets; their
        # ambiguous realized returns are excluded only from execution scoring.
        valid = valid_features & targets["label"].notna().to_numpy()
        x = features.to_numpy(dtype=np.float64)
        y = targets["label"].to_numpy(dtype=float)
        reward = targets[reward_column].to_numpy(dtype=float)
        fold_results = []
        for fold in folds:
            train_idx = fold["train_idx"]
            validation_idx = fold["validation_idx"]
            train_idx = train_idx[valid[train_idx]]
            validation_idx = validation_idx[valid[validation_idx]]
            if len(train_idx) < 500 or len(validation_idx) < 100:
                raise ValueError(f"{name} fold {fold['fold']} has insufficient valid rows")
            fold_results.append({
                "fold": fold["fold"],
                **_fit_fold(
                    x, y, train_idx, validation_idx, reward,
                    PROBABILITY_THRESHOLD,
                ),
            })
        results[name] = {
            "fold_count": len(fold_results),
            "folds": fold_results,
            "median_fixed_threshold_net_return": float(np.median([
                item["fixed_threshold"]["net_return"] for item in fold_results
            ])),
            "median_cost_aware_net_return": float(np.median([
                item["cost_aware"]["net_return"] for item in fold_results
            ])),
            "positive_cost_aware_folds": int(sum(
                item["cost_aware"]["net_return"] > 0 for item in fold_results
            )),
            "cost_sensitivity": {
                f"{multiplier:.1f}x": {
                    "round_trip_cost_fraction": ROUND_TRIP_COST * multiplier,
                    "median_fixed_threshold_net_return": float(np.median([
                        item["cost_sensitivity"][f"{multiplier:.1f}x"]["fixed_threshold"]["net_return"]
                        for item in fold_results
                    ])),
                    "median_cost_aware_net_return": float(np.median([
                        item["cost_sensitivity"][f"{multiplier:.1f}x"]["cost_aware"]["net_return"]
                        for item in fold_results
                    ])),
                    "positive_cost_aware_folds": int(sum(
                        item["cost_sensitivity"][f"{multiplier:.1f}x"]["cost_aware"]["net_return"] > 0
                        for item in fold_results
                    )),
                }
                for multiplier in COST_STRESS_MULTIPLIERS
            },
        }

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    report = {
        "symbol": "GRAMUSDT",
        "interval": "15m",
        "source": "OKX",
        "study": "fixed_horizon_vs_triple_barrier_and_cost_aware_gate",
        "data": {
            "total_source_rows": total_rows,
            "pre_holdout_rows_before_feature_engineering": pre_holdout_end,
            "excluded_validation_and_retired_holdout_rows": total_rows - pre_holdout_end,
            "features": int(features.shape[1]),
            "feature_names": list(features.columns),
        },
        "protocol": {
            "folds": 3,
            "chronological": True,
            "purge_bars": HORIZON_BARS,
            "horizon_bars": HORIZON_BARS,
            "entry": "next 15m candle open after decision candle closes",
            "fixed_horizon_exit": "close of fourth future candle",
            "triple_barrier": {
                "upper_lower_distance": f"{ATR_MULTIPLIER} * decision-time ATR(14)",
                "vertical_barrier": f"{HORIZON_BARS} bars",
                "same_candle_double_touch": "neutral label (conservative ambiguity handling)",
            },
            "round_trip_cost_fraction": ROUND_TRIP_COST,
            "cost_stress_multipliers": list(COST_STRESS_MULTIPLIERS),
            "cost_stress_policy": (
                "Re-score identical out-of-sample trades and re-apply the fixed cost-aware "
                "gate at 1.0x, 1.5x, and 2.0x the baseline round-trip cost; no refitting "
                "or threshold tuning occurs between scenarios."
            ),
            "probability_threshold": PROBABILITY_THRESHOLD,
            "cost_aware_gate": (
                "trade only when (P(direction)-P(opposite))*training-fold median absolute "
                "reward exceeds round-trip cost plus 25% uncertainty margin; timeout probability "
                "contributes zero expected payoff"
            ),
            "model": "multinomial LogisticRegression C=0.1; fold-local StandardScaler",
            "training_only_reward_scale": True,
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
    report_path = root / "triple_barrier_cost_study.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest = {
        "symbol": "GRAMUSDT", "interval": "15m", "pre_holdout_data_sha256": _frame_sha256(frame),
        "source_rows": total_rows, "pre_holdout_rows": pre_holdout_end,
        "report_sha256": _sha256(report_path), "holdout_accessed": False,
        "paper_only": True, "real_orders_enabled": False, "champion_activated": False,
    }
    (root / "study_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return report


