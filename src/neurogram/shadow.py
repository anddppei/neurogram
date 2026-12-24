"""Pure, paper-only shadow forecast lifecycle primitives.

Persistence and scheduling are deliberately injected by the deployment adapter.
This module never places orders and never writes to process-local storage.
"""
from __future__ import annotations

import hashlib
import json
import math
from math import isclose
from datetime import datetime, timedelta, timezone
from typing import Any

from .evaluation import net_round_trip_return

SYMBOL = "GRAMUSDT"
INTERVAL_MINUTES = 15


def _utc(value: str | datetime) -> datetime:
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("Timestamp must be a valid ISO-8601 value") from exc
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise ValueError("Timestamp must be a string or datetime")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Timestamps must include a timezone")
    return parsed.astimezone(timezone.utc)


def _real_number(value: Any) -> bool:
    """Reject booleans, numeric strings, infinities, and oversized integers."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def create_forecast(
    *,
    model_version: str,
    entry_time: str | datetime,
    entry_close: float,
    probability_up: float,
    threshold: float,
    horizon_bars: int = 4,
    fee_rate_per_side: float = 0.0005,
    slippage_rate_per_side: float = 0.0002,
) -> dict[str, Any]:
    """Create a deterministic pending forecast at a closed-candle boundary."""
    when = _utc(entry_time)
    values = (entry_close, probability_up, threshold, fee_rate_per_side, slippage_rate_per_side)
    if not all(_real_number(value) for value in values):
        raise ValueError("Forecast inputs must be finite numeric values")
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("model_version must be a non-empty string")
    if entry_close <= 0:
        raise ValueError("entry_close must be positive")
    if not 0.0 <= probability_up <= 1.0:
        raise ValueError("probability_up must be between 0 and 1")
    if not 0.5 < threshold <= 1.0:
        raise ValueError("threshold must be in (0.5, 1]")
    if not isinstance(horizon_bars, int) or isinstance(horizon_bars, bool) or horizon_bars < 1:
        raise ValueError("horizon_bars must be a positive integer")
    if fee_rate_per_side < 0 or slippage_rate_per_side < 0:
        raise ValueError("Fees and slippage cannot be negative")
    direction = 1 if probability_up >= threshold else (-1 if probability_up <= 1 - threshold else 0)
    target_time = when + timedelta(minutes=INTERVAL_MINUTES * horizon_bars)
    identity = {
        "symbol": SYMBOL,
        "interval": "15m",
        "model_version": str(model_version),
        "entry_time": when.isoformat(),
        "entry_close": float(entry_close),
        "probability_up": float(probability_up),
        "threshold": float(threshold),
        "horizon_bars": horizon_bars,
    }
    forecast_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "forecast_id": forecast_id,
        **identity,
        "target_time": target_time.isoformat(),
        "direction": direction,
        "fee_rate_per_side": float(fee_rate_per_side),
        "slippage_rate_per_side": float(slippage_rate_per_side),
        "status": "pending",
    }



def _validate_forecast_identity(forecast: dict[str, Any]) -> dict[str, Any]:
    """Rebuild immutable forecast identity and reject tampered records."""
    if not isinstance(forecast, dict):
        raise ValueError("Forecast record must be a dictionary")
    if not isinstance(forecast.get("horizon_bars"), int) or isinstance(forecast.get("horizon_bars"), bool):
        raise ValueError("Forecast horizon must be an integer")
    if not isinstance(forecast.get("direction"), int) or isinstance(forecast.get("direction"), bool):
        raise ValueError("Forecast direction must be an integer")
    for key in ("entry_close", "probability_up", "threshold", "fee_rate_per_side", "slippage_rate_per_side"):
        if not _real_number(forecast.get(key)):
            raise ValueError(f"Forecast {key} must be a finite numeric value")
    try:
        expected = create_forecast(
            model_version=forecast["model_version"],
            entry_time=forecast["entry_time"],
            entry_close=forecast["entry_close"],
            probability_up=forecast["probability_up"],
            threshold=forecast["threshold"],
            horizon_bars=forecast["horizon_bars"],
            fee_rate_per_side=forecast["fee_rate_per_side"],
            slippage_rate_per_side=forecast["slippage_rate_per_side"],
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Forecast identity is missing or invalid") from exc
    for key in (
        "forecast_id", "symbol", "interval", "model_version", "entry_time",
        "entry_close", "probability_up", "threshold", "horizon_bars",
        "target_time", "direction", "fee_rate_per_side", "slippage_rate_per_side",
    ):
        if forecast.get(key) != expected[key]:
            raise ValueError(f"Forecast identity mismatch: {key}")
    return expected


def settle_forecast(
    forecast: dict[str, Any],
    *,
    future_close: float,
    settled_at: str | datetime,
) -> dict[str, Any]:
    """Return a new settled record; the input record is never mutated."""
    _validate_forecast_identity(forecast)
    if forecast.get("status") != "pending":
        raise ValueError("Only pending forecasts can be settled")
    if not _real_number(future_close) or future_close <= 0:
        raise ValueError("future_close must be a finite positive number")
    target_time = _utc(forecast["target_time"])
    settled_time = _utc(settled_at)
    if settled_time < target_time:
        raise ValueError("Forecast cannot settle before its target time")
    gross_return = float(future_close) / float(forecast["entry_close"]) - 1.0
    direction = int(forecast["direction"])
    net_return = (
        net_round_trip_return(
            direction, gross_return,
            float(forecast["fee_rate_per_side"]),
            float(forecast["slippage_rate_per_side"]),
        )
        if direction else 0.0
    )
    return {
        **forecast,
        "status": "settled",
        "settled_at": settled_time.isoformat(),
        "future_close": float(future_close),
        "gross_return": gross_return,
        "net_return": net_return,
        "directional_hit": bool(direction and direction * gross_return > 0),
    }


def summarize_forecasts(forecasts: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize settled shadow records in entry-time order.

    Neutral forecasts remain visible in coverage counts but are excluded from
    directional trade metrics. Directional correctness and net profitability
    are reported separately because a correct direction can still lose after
    fees and slippage.
    """
    seen: set[str] = set()
    settled: list[dict[str, Any]] = []
    for forecast in forecasts:
        forecast_id = str(forecast.get("forecast_id", ""))
        if not forecast_id or forecast_id in seen:
            raise ValueError("Forecast IDs must be present and unique")
        seen.add(forecast_id)
        _validate_forecast_identity(forecast)
        if forecast.get("status") != "settled":
            raise ValueError("Only settled forecasts can be summarized")
        try:
            settled_at = _utc(forecast["settled_at"])
            target_time = _utc(forecast["target_time"])
            raw_future_close = forecast["future_close"]
            raw_gross_return = forecast["gross_return"]
            raw_net_return = forecast["net_return"]
            direction = forecast["direction"]
            if not all(_real_number(value) for value in (raw_future_close, raw_gross_return, raw_net_return)):
                raise ValueError("Settlement metrics must be finite numeric values")
            future_close = float(raw_future_close)
            gross_return = float(raw_gross_return)
            net_return = float(raw_net_return)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Settled forecast outcome is missing or invalid") from exc
        if settled_at < target_time:
            raise ValueError("Forecast cannot settle before its target time")
        if not math.isfinite(future_close) or future_close <= 0:
            raise ValueError("future_close must be finite and positive")
        expected_gross = future_close / float(forecast["entry_close"]) - 1.0
        if not isclose(gross_return, expected_gross, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("gross_return does not match settled prices")
        if direction not in (-1, 0, 1) or isinstance(direction, bool):
            raise ValueError("direction must be -1, 0, or 1")
        expected_net = (
            net_round_trip_return(
                direction, expected_gross,
                float(forecast["fee_rate_per_side"]),
                float(forecast["slippage_rate_per_side"]),
            ) if direction else 0.0
        )
        if not math.isfinite(net_return) or net_return <= -1.0 or not isclose(
            net_return, expected_net, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError("net_return does not match prices and costs")
        expected_hit = bool(direction and direction * expected_gross > 0)
        if forecast.get("directional_hit") is not expected_hit:
            raise ValueError("directional_hit does not match settled prices")
        settled.append(forecast)

    settled.sort(key=lambda item: (_utc(item["entry_time"]), item["forecast_id"]))
    trades = [item for item in settled if int(item["direction"]) != 0]
    directional_hits = sum(bool(item["directional_hit"]) for item in trades)
    net_wins = sum(float(item["net_return"]) > 0 for item in trades)
    gains = sum(float(item["net_return"]) for item in trades if item["net_return"] > 0)
    losses = -sum(float(item["net_return"]) for item in trades if item["net_return"] < 0)
    equity = 1.0
    peak = 1.0
    max_drawdown = 0.0
    for item in trades:
        equity *= 1.0 + float(item["net_return"])
        peak = max(peak, equity)
        if peak > 0:
            max_drawdown = max(max_drawdown, (peak - equity) / peak)

    trade_count = len(trades)
    return {
        "symbol": SYMBOL,
        "interval": "15m",
        "settled_forecasts": len(settled),
        "directional_trades": trade_count,
        "neutral_forecasts": len(settled) - trade_count,
        "directional_hits": directional_hits,
        "directional_hit_rate": directional_hits / trade_count if trade_count else None,
        "wins": net_wins,
        "net_win_rate": net_wins / trade_count if trade_count else None,
        "mean_net_return": (
            sum(float(item["net_return"]) for item in trades) / trade_count
            if trade_count else None
        ),
        "net_profit_factor": gains / losses if losses > 0 else None,
        "compounded_net_return": equity - 1.0 if trade_count else None,
        "max_drawdown": max_drawdown if trade_count else None,
        "status": "observational_only",
    }
