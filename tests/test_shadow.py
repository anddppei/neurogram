from datetime import datetime, timedelta, timezone

import pytest

from neurogram.shadow import create_forecast, settle_forecast


def test_forecast_is_deterministic_and_locked_to_gramusdt():
    kwargs = {
        "model_version": "candidate-001",
        "entry_time": "2026-12-24T12:00:00Z",
        "entry_close": 10.0,
        "probability_up": 0.8,
        "threshold": 0.63,
    }
    first = create_forecast(**kwargs)
    second = create_forecast(**kwargs)
    assert first["forecast_id"] == second["forecast_id"]
    assert first["symbol"] == "GRAMUSDT"
    assert first["interval"] == "15m"
    assert first["direction"] == 1
    assert first["status"] == "pending"


def test_neutral_forecast_is_logged_but_not_scored_as_a_trade():
    forecast = create_forecast(
        model_version="candidate-001",
        entry_time="2026-12-24T12:00:00Z",
        entry_close=10.0,
        probability_up=0.52,
        threshold=0.63,
    )
    settled = settle_forecast(
        forecast,
        future_close=10.1,
        settled_at="2026-12-24T13:00:00Z",
    )
    assert settled["direction"] == 0
    assert settled["net_return"] == 0.0
    assert settled["directional_hit"] is False
    assert forecast["status"] == "pending"


def test_settlement_applies_round_trip_costs_and_requires_target_time():
    forecast = create_forecast(
        model_version="candidate-001",
        entry_time="2026-12-24T12:00:00Z",
        entry_close=100.0,
        probability_up=0.9,
        threshold=0.63,
    )
    with pytest.raises(ValueError, match="before its target"):
        settle_forecast(forecast, future_close=101.0, settled_at="2026-12-24T12:45:00Z")
    settled = settle_forecast(
        forecast, future_close=101.0, settled_at="2026-12-24T13:00:00Z"
    )
    assert settled["status"] == "settled"
    assert settled["directional_hit"] is True
    assert settled["net_return"] == pytest.approx(0.0086)


def test_forecast_rejects_naive_timestamps_and_bad_inputs():
    with pytest.raises(ValueError, match="timezone"):
        create_forecast(
            model_version="candidate-001",
            entry_time=datetime(2026, 12, 24, 12, 0),
            entry_close=10.0,
            probability_up=0.8,
            threshold=0.63,
        )
    with pytest.raises(ValueError, match="positive"):
        create_forecast(
            model_version="candidate-001",
            entry_time="2026-12-24T12:00:00Z",
            entry_close=0,
            probability_up=0.8,
            threshold=0.63,
        )


def test_settlement_cannot_be_applied_twice():
    forecast = create_forecast(
        model_version="candidate-001",
        entry_time="2026-12-24T12:00:00Z",
        entry_close=10.0,
        probability_up=0.9,
        threshold=0.63,
    )
    settled = settle_forecast(
        forecast, future_close=10.2, settled_at="2026-12-24T13:00:00Z"
    )
    with pytest.raises(ValueError, match="Only pending"):
        settle_forecast(settled, future_close=10.3, settled_at="2026-12-24T13:15:00Z")
