import pytest

from neurogram.risk import evaluate_risk


def valid_risk_snapshot():
    return {
        "symbol": "GRAMUSDT",
        "requested_risk_fraction": 0.002,
        "daily_pnl_fraction": -0.004,
        "equity_drawdown_fraction": 0.025,
        "consecutive_losses": 1,
    }


def test_risk_governor_approves_within_hard_limits():
    result = evaluate_risk(valid_risk_snapshot())
    assert result["approved"] is True
    assert result["risk_fraction"] == pytest.approx(0.002)
    assert result["max_risk_fraction"] == pytest.approx(0.005)
    assert result["paper_only"] is True


@pytest.mark.parametrize("field,value,reason", [
    ("symbol", "BTCUSDT", "unsupported_symbol"),
    ("requested_risk_fraction", 0.006, "requested_risk_exceeds_hard_cap"),
    ("daily_pnl_fraction", -0.02, "daily_loss_limit_reached"),
    ("equity_drawdown_fraction", 0.10, "maximum_drawdown_limit_reached"),
    ("consecutive_losses", 3, "consecutive_loss_cooldown_required"),
    ("daily_pnl_fraction", None, "daily_pnl_missing_or_invalid"),
    ("equity_drawdown_fraction", float("nan"), "equity_drawdown_missing_or_invalid"),
    ("consecutive_losses", True, "consecutive_loss_count_missing_or_invalid"),
])
def test_risk_governor_vetoes_unsafe_or_unknown_state(field, value, reason):
    snapshot = valid_risk_snapshot()
    snapshot[field] = value
    result = evaluate_risk(snapshot)
    assert result["approved"] is False
    assert result["risk_fraction"] == 0.0
    assert result["risk_escalation_detected"] is True
    assert reason in result["reasons"]


def test_risk_governor_fails_closed_for_non_mapping_input():
    result = evaluate_risk(None)
    assert result["approved"] is False
    assert result["risk_fraction"] == 0.0
