import pytest

from neurogram.pipeline import evaluate_paper_decision


def valid_inputs():
    decision = {
        "symbol": "GRAMUSDT",
        "candle_closed": True,
        "data_fresh": True,
        "data_quality": 0.99,
        "calibrated": True,
        "out_of_distribution": False,
        "counter_evidence_reviewed": True,
        # Deliberately forged approval: pipeline must replace this field.
        "risk_governor": {
            "approved": True,
            "risk_escalation_detected": False,
            "risk_fraction": 0.004,
            "max_risk_fraction": 0.005,
        },
        "scenarios": [
            {
                "action": "LONG", "probability": 0.72,
                "expected_net_edge": 0.0012,
                "supporting_evidence": ["15m momentum"],
                "contradicting_evidence": ["4H resistance"],
                "invalidation": "15m close below swing low",
                "horizon_bars": 4,
            },
            {
                "action": "SHORT", "probability": 0.18,
                "expected_net_edge": -0.0008,
                "supporting_evidence": ["short pullback"],
                "contradicting_evidence": ["1H trend up"],
                "invalidation": "15m close above local high",
                "horizon_bars": 4,
            },
        ],
    }
    risk = {
        "symbol": "GRAMUSDT",
        "requested_risk_fraction": 0.002,
        "daily_pnl_fraction": -0.004,
        "equity_drawdown_fraction": 0.025,
        "consecutive_losses": 1,
    }
    return decision, risk


def test_pipeline_runs_independent_risk_then_decision():
    decision, risk = valid_inputs()
    result = evaluate_paper_decision(decision, risk)
    assert result["approved"] is True
    assert result["action"] == "LONG"
    assert result["risk"]["risk_fraction"] == pytest.approx(0.002)
    assert result["decision"]["risk_fraction"] == pytest.approx(0.002)
    assert result["paper_only"] is True
    assert result["execution_enabled"] is False
    assert decision["risk_governor"]["risk_fraction"] == 0.004


def test_pipeline_overrides_forged_risk_approval_and_vetoes():
    decision, risk = valid_inputs()
    risk["consecutive_losses"] = 3
    result = evaluate_paper_decision(decision, risk)
    assert result["approved"] is False
    assert result["action"] == "NO TRADE"
    assert result["risk"]["approved"] is False
    assert result["decision"]["approved"] is False
    assert result["execution_enabled"] is False


def test_pipeline_fails_closed_when_risk_snapshot_is_missing():
    decision, _ = valid_inputs()
    result = evaluate_paper_decision(decision, None)
    assert result["action"] == "NO TRADE"
    assert result["approved"] is False


def test_pipeline_does_not_allow_other_symbols():
    decision, risk = valid_inputs()
    decision["symbol"] = "BTCUSDT"
    result = evaluate_paper_decision(decision, risk)
    assert result["action"] == "NO TRADE"
    assert result["decision"]["approved"] is False
