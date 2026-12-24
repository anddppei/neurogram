"""Paper-only orchestration joining the independent risk and decision gates.

This is an adapter-neutral, deterministic boundary. It has no exchange client,
order executor, persistence, scheduler, or network access.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from .decision import decide
from .risk import evaluate_risk


def evaluate_paper_decision(
    decision_snapshot: dict[str, Any],
    risk_snapshot: dict[str, Any],
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run risk first, then decision; the caller cannot inject risk approval.

    The independent risk result always replaces any risk_governor field supplied
    in the decision snapshot. Missing/invalid risk state therefore fails closed.
    """
    risk_result = evaluate_risk(risk_snapshot)
    if not isinstance(decision_snapshot, dict):
        decision_input: dict[str, Any] = {}
    else:
        decision_input = deepcopy(decision_snapshot)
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
