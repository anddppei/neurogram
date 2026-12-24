"""Paper-only orchestration joining decision, risk, and shadow evaluation.

This module is adapter-neutral. It has no exchange client, order executor,
persistence, scheduler, or network access.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from .decision import decide
from .risk import evaluate_risk
from .shadow import create_forecast


def evaluate_paper_decision(
    decision_snapshot: dict[str, Any],
    risk_snapshot: dict[str, Any],
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run risk first, then decision; caller-supplied risk approval is ignored."""
    risk_result = evaluate_risk(risk_snapshot)
    decision_input = deepcopy(decision_snapshot) if isinstance(decision_snapshot, dict) else {}
    decision_input["risk_governor"] = risk_result
    decision_result = decide(decision_input, policy=policy)

    approved = risk_result["approved"] and decision_result["approved"]
    return {
        "symbol": "GRAMUSDT",
        "interval": "15m",
        "risk": risk_result,
        "decision": decision_result,
        "approved": approved,
        "action": decision_result["action"] if approved else "NO TRADE",
        "paper_only": True,
        "execution_enabled": False,
        "status": "paper_decision_approved" if approved else "paper_decision_vetoed",
    }


def evaluate_and_create_shadow_forecast(
    decision_snapshot: dict[str, Any],
    risk_snapshot: dict[str, Any],
    *,
    model_version: str,
    entry_time: str,
    entry_close: float,
    shadow_threshold: float = 0.63,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one decision and create a shadow forecast only if approved.

    The forecast uses the LONG scenario probability as P(up), rather than
    assuming LONG and SHORT probabilities are exact complements. Vetoed and
    abstaining decisions create no directional forecast.
    """
    result = evaluate_paper_decision(decision_snapshot, risk_snapshot, policy)
    result["shadow_forecast"] = None
    if not result["approved"]:
        result["shadow_status"] = "not_created_decision_vetoed"
        return result

    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("model_version must be a non-empty string")
    scenarios = decision_snapshot.get("scenarios") if isinstance(decision_snapshot, dict) else None
    if not isinstance(scenarios, list):
        raise ValueError("Approved decision is missing its scenario list")
    long_scenarios = [
        item for item in scenarios
        if isinstance(item, dict) and item.get("action") == "LONG"
    ]
    short_scenarios = [
        item for item in scenarios
        if isinstance(item, dict) and item.get("action") == "SHORT"
    ]
    if len(long_scenarios) != 1 or len(short_scenarios) != 1:
        raise ValueError("Exactly one LONG and one SHORT scenario are required")
    probability_up = long_scenarios[0].get("probability")
    if not isinstance(probability_up, (int, float)) or isinstance(probability_up, bool):
        raise ValueError("LONG scenario probability is invalid")

    horizon_bars = result["decision"]["selected_scenario"]["horizon_bars"]
    forecast = create_forecast(
        model_version=model_version,
        entry_time=entry_time,
        entry_close=entry_close,
        probability_up=float(probability_up),
        threshold=shadow_threshold,
        horizon_bars=horizon_bars,
    )
    if forecast["direction"] == 0:
        raise ValueError("Approved decision conflicts with the shadow threshold")
    if forecast["direction"] == 1 and result["action"] != "LONG":
        raise ValueError("Shadow direction conflicts with approved decision")
    if forecast["direction"] == -1 and result["action"] != "SHORT":
        raise ValueError("Shadow direction conflicts with approved decision")

    result["shadow_forecast"] = forecast
    result["shadow_status"] = "pending_shadow_forecast_created"
    return result
