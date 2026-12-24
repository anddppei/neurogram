from datetime import datetime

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


def test_summary_counts_neutral_and_compounds_directional_results():
    from neurogram.shadow import summarize_forecasts

    first = create_forecast(
        model_version="candidate-001", entry_time="2026-12-24T12:00:00Z",
        entry_close=100.0, probability_up=0.9, threshold=0.63,
    )
    second = create_forecast(
        model_version="candidate-001", entry_time="2026-12-24T13:00:00Z",
        entry_close=100.0, probability_up=0.52, threshold=0.63,
    )
    third = create_forecast(
        model_version="candidate-001", entry_time="2026-12-24T14:00:00Z",
        entry_close=100.0, probability_up=0.1, threshold=0.63,
    )
    records = [
        settle_forecast(first, future_close=101.0, settled_at="2026-12-24T13:00:00Z"),
        settle_forecast(second, future_close=105.0, settled_at="2026-12-24T14:00:00Z"),
        settle_forecast(third, future_close=99.0, settled_at="2026-12-24T15:00:00Z"),
    ]
    summary = summarize_forecasts(records)
    assert summary["settled_forecasts"] == 3
    assert summary["directional_trades"] == 2
    assert summary["neutral_forecasts"] == 1
    assert summary["wins"] == 2
    assert summary["directional_hit_rate"] == 1.0
    assert summary["compounded_net_return"] == pytest.approx(
        (1 + records[0]["net_return"]) * (1 + records[2]["net_return"]) - 1
    )
    assert summary["status"] == "observational_only"


def test_summary_rejects_pending_and_duplicate_records():
    from neurogram.shadow import summarize_forecasts

    pending = create_forecast(
        model_version="candidate-001", entry_time="2026-12-24T12:00:00Z",
        entry_close=10.0, probability_up=0.9, threshold=0.63,
    )
    with pytest.raises(ValueError, match="Only settled"):
        summarize_forecasts([pending])
    settled = settle_forecast(
        pending, future_close=10.2, settled_at="2026-12-24T13:00:00Z"
    )
    with pytest.raises(ValueError, match="unique"):
        summarize_forecasts([settled, settled])


def test_summary_separates_directional_hits_from_net_wins():
    from neurogram.shadow import summarize_forecasts

    forecast = create_forecast(
        model_version="candidate-001", entry_time="2026-12-24T16:00:00Z",
        entry_close=100.0, probability_up=0.9, threshold=0.63,
    )
    # Correct direction, but the 0.05% move is smaller than round-trip costs.
    settled = settle_forecast(
        forecast, future_close=100.05, settled_at="2026-12-24T17:00:00Z"
    )
    summary = summarize_forecasts([settled])
    assert summary["directional_hits"] == 1
    assert summary["directional_hit_rate"] == 1.0
    assert summary["wins"] == 0
    assert summary["net_win_rate"] == 0.0
    assert summary["net_profit_factor"] == 0.0



def test_settlement_rejects_tampered_forecast_identity():
    forecast = create_forecast(
        model_version="candidate-001",
        entry_time="2026-12-24T12:00:00Z",
        entry_close=10.0,
        probability_up=0.9,
        threshold=0.63,
    )
    forecast["entry_close"] = 9.0
    with pytest.raises(ValueError, match="identity mismatch"):
        settle_forecast(
            forecast, future_close=10.2, settled_at="2026-12-24T13:00:00Z"
        )


def test_summary_rejects_forged_settlement_metrics():
    from neurogram.shadow import summarize_forecasts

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
    settled["net_return"] = 0.99
    with pytest.raises(ValueError, match="net_return does not match"):
        summarize_forecasts([settled])


def test_summary_rejects_forged_directional_hit():
    from neurogram.shadow import summarize_forecasts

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
    settled["directional_hit"] = False
    with pytest.raises(ValueError, match="directional_hit does not match"):
        summarize_forecasts([settled])

@pytest.mark.parametrize(
    "field,value",
    [
        ("entry_close", True),
        ("probability_up", False),
        ("threshold", True),
        ("fee_rate_per_side", False),
        ("slippage_rate_per_side", True),
        ("horizon_bars", True),
    ],
)
def test_forecast_rejects_boolean_numeric_inputs(field, value):
    kwargs = {
        "model_version": "candidate-001",
        "entry_time": "2026-12-24T12:00:00Z",
        "entry_close": 10.0,
        "probability_up": 0.9,
        "threshold": 0.63,
    }
    kwargs[field] = value
    with pytest.raises(ValueError):
        create_forecast(**kwargs)


def test_forecast_rejects_empty_model_version_and_invalid_timestamp_type():
    with pytest.raises(ValueError, match="model_version"):
        create_forecast(
            model_version=" ",
            entry_time="2026-12-24T12:00:00Z",
            entry_close=10.0,
            probability_up=0.9,
            threshold=0.63,
        )
    with pytest.raises(ValueError, match="Timestamp"):
        create_forecast(
            model_version="candidate-001",
            entry_time=123,
            entry_close=10.0,
            probability_up=0.9,
            threshold=0.63,
        )


def test_summary_rejects_boolean_direction_and_numeric_string_metrics():
    from neurogram.shadow import summarize_forecasts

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
    settled["direction"] = True
    with pytest.raises(ValueError, match="direction"):
        summarize_forecasts([settled])

    settled = settle_forecast(
        forecast, future_close=10.2, settled_at="2026-12-24T13:00:00Z"
    )
    settled["net_return"] = str(settled["net_return"])
    with pytest.raises(ValueError, match="finite numeric"):
        summarize_forecasts([settled])
