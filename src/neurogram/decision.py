"""Deterministic, fail-closed decision gate for GRAMUSDT paper research.

This module does not execute orders. It converts a validated forecast packet into
LONG, SHORT, or NO TRADE while enforcing independent risk-governor approval.
"""
from __future__ import annotations

from math import isfinite
from typing import Any

ALLOWED_SYMBOL = "GRAMUSDT"
ALLOWED_ACTIONS = {"LONG", "SHORT"}


def _is_probability(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value) and 0.0 <= value <= 1.0


def _is_nonnegative(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value) and value >= 0.0


def _no_trade(reasons: list[str], *, symbol: str = ALLOWED_SYMBOL) -> dict:
    return {
        "symbol": symbol,
        "action": "NO TRADE",
        "approved": False,
        "risk_fraction": 0.0,
        "selected_scenario": None,
        "reasons": list(dict.fromkeys(reasons)),
        "paper_only": True,
    }


def decide(snapshot: dict, policy: dict | None = None) -> dict:
    """Evaluate one completed-candle forecast; fail closed on missing/invalid evidence.

    Required snapshot keys:
      symbol, candle_closed, data_fresh, data_quality, calibrated, out_of_distribution,
      counter_evidence_reviewed, scenarios, risk_governor.

    Each directional scenario contains action, probability, expected_net_edge,
    supporting_evidence, contradicting_evidence, invalidation, and horizon_bars.
    The independent risk governor contains approved, risk_fraction, max_risk_fraction,
    and risk_escalation_detected (must be explicitly false).
    """
    rules = {
        "minimum_probability": 0.60,
        "minimum_probability_margin": 0.10,
        "minimum_data_quality": 0.95,
        "minimum_net_edge": 0.0005,
    }
    # Configuration may make gates stricter, never weaker than the safety floors.
    if policy:
        for key, floor in rules.items():
            candidate = policy.get(key)
            if (isinstance(candidate, (int, float)) and not isinstance(candidate, bool)
                    and isfinite(candidate)):
                rules[key] = max(floor, float(candidate))
    reasons: list[str] = []

    if not isinstance(snapshot, dict):
        return _no_trade(["invalid_snapshot"])
    symbol = str(snapshot.get("symbol", "")).upper()
    if symbol != ALLOWED_SYMBOL:
        reasons.append("unsupported_symbol")
    if snapshot.get("candle_closed") is not True:
        reasons.append("decision_candle_not_closed")
    if snapshot.get("data_fresh") is not True:
        reasons.append("data_stale_or_freshness_unverified")
    quality = snapshot.get("data_quality")
    if not _is_probability(quality) or quality < rules["minimum_data_quality"]:
        reasons.append("data_quality_below_minimum_or_invalid")
    if snapshot.get("calibrated") is not True:
        reasons.append("probabilities_not_verified_calibrated")
    if snapshot.get("out_of_distribution") is not False:
        reasons.append("out_of_distribution_or_status_unknown")
    if snapshot.get("counter_evidence_reviewed") is not True:
        reasons.append("counter_evidence_review_not_confirmed")

    governor = snapshot.get("risk_governor")
    if not isinstance(governor, dict) or governor.get("approved") is not True:
        reasons.append("independent_risk_governor_not_approved")
        risk_fraction = 0.0
    else:
        if governor.get("risk_escalation_detected") is not False:
            reasons.append("risk_escalation_or_post_loss_behavior_detected_or_unknown")
        risk_fraction = governor.get("risk_fraction")
        max_risk = governor.get("max_risk_fraction")
        if (not _is_nonnegative(risk_fraction) or not _is_nonnegative(max_risk)
                or risk_fraction <= 0 or risk_fraction > max_risk):
            reasons.append("risk_budget_invalid_or_exceeds_independent_limit")
            risk_fraction = 0.0

    scenarios = snapshot.get("scenarios")
    if not isinstance(scenarios, list):
        reasons.append("scenarios_missing_or_invalid")
        scenarios = []
    valid: dict[str, dict] = {}
    for item in scenarios:
        if not isinstance(item, dict):
            continue
        action = item.get("action")
        if action not in ALLOWED_ACTIONS or action in valid:
            continue
        probability = item.get("probability")
        edge = item.get("expected_net_edge")
        support = item.get("supporting_evidence")
        contradiction = item.get("contradicting_evidence")
        invalidation = item.get("invalidation")
        horizon = item.get("horizon_bars")
        if (not _is_probability(probability) or not isinstance(edge, (int, float))
                or isinstance(edge, bool) or not isfinite(edge)
                or not isinstance(support, list) or not support
                or not isinstance(contradiction, list)
                or not isinstance(invalidation, str) or not invalidation.strip()
                or not isinstance(horizon, int) or isinstance(horizon, bool) or horizon <= 0):
            continue
        valid[action] = item

    if set(valid) != ALLOWED_ACTIONS:
        reasons.append("both_directional_scenarios_with_evidence_required")
    if reasons:
        return _no_trade(reasons, symbol=symbol or ALLOWED_SYMBOL)

    long_s, short_s = valid["LONG"], valid["SHORT"]
    ranked = sorted((long_s, short_s), key=lambda x: x["probability"], reverse=True)
    best, other = ranked
    if best["probability"] < rules["minimum_probability"]:
        reasons.append("best_directional_probability_below_threshold")
    if best["probability"] - other["probability"] < rules["minimum_probability_margin"]:
        reasons.append("directional_probabilities_too_close")
    if best["expected_net_edge"] < rules["minimum_net_edge"]:
        reasons.append("expected_net_edge_below_cost_aware_minimum")
    if reasons:
        return _no_trade(reasons, symbol=symbol)

    return {
        "symbol": ALLOWED_SYMBOL,
        "action": best["action"],
        "approved": True,
        "risk_fraction": float(risk_fraction),
        "selected_scenario": {
            "probability": float(best["probability"]),
            "expected_net_edge": float(best["expected_net_edge"]),
            "supporting_evidence": list(best["supporting_evidence"]),
            "contradicting_evidence": list(best["contradicting_evidence"]),
            "invalidation": best["invalidation"],
            "horizon_bars": best["horizon_bars"],
        },
        "reasons": ["all_decision_gates_passed"],
        "paper_only": True,
    }
