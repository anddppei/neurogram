"""Independent deterministic paper-risk governor for GRAMUSDT.

This module only approves or vetoes a proposed paper risk budget. It does not
size live positions, access exchange credentials, or execute orders.
"""
from __future__ import annotations

from math import isfinite
from typing import Any

SYMBOL = "GRAMUSDT"

# Conservative research guardrails, not optimized trading parameters.
HARD_MAX_RISK_FRACTION = 0.005
MAX_DAILY_LOSS_FRACTION = 0.02
MAX_EQUITY_DRAWDOWN_FRACTION = 0.10
MAX_CONSECUTIVE_LOSSES = 3


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
    )


def evaluate_risk(snapshot: dict) -> dict:
    """Fail-closed independent veto for a proposed paper decision.

    Required keys: symbol, requested_risk_fraction, daily_pnl_fraction,
    equity_drawdown_fraction, consecutive_losses.
    """
    reasons: list[str] = []
    if not isinstance(snapshot, dict):
        snapshot = {}
        reasons.append("invalid_risk_snapshot")

    if snapshot.get("symbol") != SYMBOL:
        reasons.append("unsupported_symbol")

    requested = snapshot.get("requested_risk_fraction")
    if not _finite_number(requested) or requested <= 0:
        reasons.append("invalid_requested_risk")
        requested = 0.0
    elif requested > HARD_MAX_RISK_FRACTION:
        reasons.append("requested_risk_exceeds_hard_cap")

    daily_pnl = snapshot.get("daily_pnl_fraction")
    if not _finite_number(daily_pnl):
        reasons.append("daily_pnl_missing_or_invalid")
    elif daily_pnl <= -MAX_DAILY_LOSS_FRACTION:
        reasons.append("daily_loss_limit_reached")

    drawdown = snapshot.get("equity_drawdown_fraction")
    if not _finite_number(drawdown) or not 0 <= drawdown <= 1:
        reasons.append("equity_drawdown_missing_or_invalid")
    elif drawdown >= MAX_EQUITY_DRAWDOWN_FRACTION:
        reasons.append("maximum_drawdown_limit_reached")

    losses = snapshot.get("consecutive_losses")
    if not isinstance(losses, int) or isinstance(losses, bool) or losses < 0:
        reasons.append("consecutive_loss_count_missing_or_invalid")
    elif losses >= MAX_CONSECUTIVE_LOSSES:
        reasons.append("consecutive_loss_cooldown_required")

    approved = not reasons
    return {
        "symbol": SYMBOL,
        "approved": approved,
        "risk_fraction": float(requested) if approved else 0.0,
        "max_risk_fraction": HARD_MAX_RISK_FRACTION,
        "risk_escalation_detected": not approved,
        "reasons": reasons or ["all_independent_risk_checks_passed"],
        "paper_only": True,
    }
