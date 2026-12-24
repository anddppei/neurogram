import pytest

from neurogram.decision import decide


def valid_snapshot():
    return {
        "symbol": "GRAMUSDT",
        "candle_closed": True,
        "data_fresh": True,
        "data_quality": 0.99,
        "calibrated": True,
        "out_of_distribution": False,
        "counter_evidence_reviewed": True,
        "risk_governor": {
            "approved": True,
            "risk_escalation_detected": False,
            "risk_fraction": 0.002,
            "max_risk_fraction": 0.005,
        },
        "scenarios": [
            {
                "action": "LONG",
                "probability": 0.72,
                "expected_net_edge": 0.0012,
                "supporting_evidence": ["15m momentum positive", "1H trend aligned"],
                "contradicting_evidence": ["4H resistance nearby"],
                "invalidation": "15m close below confirmed swing low",
                "horizon_bars": 4,
            },
            {
                "action": "SHORT",
                "probability": 0.18,
                "expected_net_edge": -0.0008,
                "supporting_evidence": ["weak short-term pullback"],
                "contradicting_evidence": ["higher-timeframe trend up"],
                "invalidation": "15m close above local high",
                "horizon_bars": 4,
            },
        ],
    }


def test_valid_evidence_selects_paper_long():
    result = decide(valid_snapshot())
    assert result["action"] == "LONG"
    assert result["approved"] is True
    assert result["paper_only"] is True
    assert result["risk_fraction"] == pytest.approx(0.002)


def test_no_trade_when_candle_is_not_closed():
    snapshot = valid_snapshot()
    snapshot["candle_closed"] = False
    result = decide(snapshot)
    assert result["action"] == "NO TRADE"
    assert "decision_candle_not_closed" in result["reasons"]


def test_no_trade_when_probabilities_are_not_calibrated():
    snapshot = valid_snapshot()
    snapshot["calibrated"] = False
    assert decide(snapshot)["action"] == "NO TRADE"


def test_no_trade_when_out_of_distribution():
    snapshot = valid_snapshot()
    snapshot["out_of_distribution"] = True
    assert decide(snapshot)["action"] == "NO TRADE"


def test_no_trade_when_counter_evidence_was_not_reviewed():
    snapshot = valid_snapshot()
    snapshot["counter_evidence_reviewed"] = False
    assert decide(snapshot)["action"] == "NO TRADE"


def test_no_trade_when_risk_governor_vetoes():
    snapshot = valid_snapshot()
    snapshot["risk_governor"]["approved"] = False
    result = decide(snapshot)
    assert result["action"] == "NO TRADE"
    assert "independent_risk_governor_not_approved" in result["reasons"]


def test_model_cannot_exceed_independent_risk_limit():
    snapshot = valid_snapshot()
    snapshot["risk_governor"]["risk_fraction"] = 0.01
    assert decide(snapshot)["action"] == "NO TRADE"


def test_no_trade_when_directional_probabilities_are_too_close():
    snapshot = valid_snapshot()
    snapshot["scenarios"][0]["probability"] = 0.62
    snapshot["scenarios"][1]["probability"] = 0.55
    assert decide(snapshot)["action"] == "NO TRADE"


def test_no_trade_when_net_edge_does_not_cover_minimum():
    snapshot = valid_snapshot()
    snapshot["scenarios"][0]["expected_net_edge"] = 0.0001
    assert decide(snapshot)["action"] == "NO TRADE"


def test_no_trade_when_data_is_stale_or_low_quality():
    snapshot = valid_snapshot()
    snapshot["data_fresh"] = False
    assert decide(snapshot)["action"] == "NO TRADE"
    snapshot = valid_snapshot()
    snapshot["data_quality"] = 0.8
    assert decide(snapshot)["action"] == "NO TRADE"


def test_no_trade_when_counter_scenario_is_missing():
    snapshot = valid_snapshot()
    snapshot["scenarios"].pop()
    assert decide(snapshot)["action"] == "NO TRADE"


def test_no_trade_for_any_other_symbol():
    snapshot = valid_snapshot()
    snapshot["symbol"] = "BTCUSDT"
    assert decide(snapshot)["action"] == "NO TRADE"


def test_no_trade_when_supporting_evidence_is_missing():
    snapshot = valid_snapshot()
    snapshot["scenarios"][0]["supporting_evidence"] = []
    assert decide(snapshot)["action"] == "NO TRADE"


def test_no_trade_when_risk_escalation_or_revenge_behavior_is_detected():
    snapshot = valid_snapshot()
    snapshot["risk_governor"]["risk_escalation_detected"] = True
    result = decide(snapshot)
    assert result["action"] == "NO TRADE"
    assert "risk_escalation_or_post_loss_behavior_detected_or_unknown" in result["reasons"]


def test_no_trade_when_risk_escalation_status_is_unknown():
    snapshot = valid_snapshot()
    snapshot["risk_governor"].pop("risk_escalation_detected")
    assert decide(snapshot)["action"] == "NO TRADE"



def test_policy_cannot_weaken_safety_thresholds():
    snapshot = valid_snapshot()
    snapshot["scenarios"][0]["probability"] = 0.58
    snapshot["scenarios"][1]["probability"] = 0.20
    result = decide(snapshot, {
        "minimum_probability": 0.10,
        "minimum_probability_margin": 0.01,
        "minimum_data_quality": 0.10,
        "minimum_net_edge": 0.0,
    })
    assert result["action"] == "NO TRADE"
    assert "best_directional_probability_below_threshold" in result["reasons"]
