"""Pure, paper-only shadow forecast lifecycle primitives.

Persistence and scheduling are deliberately injected by the deployment adapter.
This module never places orders and never writes to process-local storage.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from typing import Any

from .evaluation import net_round_trip_return

SYMBOL = "GRAMUSDT"
INTERVAL_MINUTES = 15


def _utc(value: str | datetime) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    if parsed.tzinfo is None:
        raise ValueError("Timestamps must include a timezone")
    return parsed.astimezone(timezone.utc)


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
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Forecast inputs must be finite numbers")
    if entry_close <= 0:
        raise ValueError("entry_close must be positive")
    if not 0.0 <= probability_up <= 1.0:
        raise ValueError("probability_up must be between 0 and 1")
    if not 0.5 < threshold <= 1.0:
        raise ValueError("threshold must be in (0.5, 1]")
    if not isinstance(horizon_bars, int) or horizon_bars < 1:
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


def settle_forecast(
    forecast: dict[str, Any],
    *,
    future_close: float,
    settled_at: str | datetime,
) -> dict[str, Any]:
    """Return a new settled record; the input record is never mutated."""
    if forecast.get("symbol") != SYMBOL or forecast.get("interval") != "15m":
        raise ValueError("Shadow evaluation is locked to GRAMUSDT 15m")
    if forecast.get("status") != "pending":
        raise ValueError("Only pending forecasts can be settled")
    if not math.isfinite(float(future_close)) or future_close <= 0:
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
