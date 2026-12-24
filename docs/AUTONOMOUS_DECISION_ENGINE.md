# NEUROGRAM Autonomous Decision Engine

## Goal

NEUROGRAM should not copy trader signals or blindly execute fixed indicator rules. It should
form explicit hypotheses about the current GRAMUSDT market state, compare competing scenarios,
estimate uncertainty and costs, and choose a bounded research/paper action. “Thinking” here means
a transparent, testable decision process—not an unsupported claim of human-like consciousness.

## Decision cycle

On each completed 15m decision candle:

1. **Observe** — load validated GRAMUSDT data and only closed 1m/5m/15m/1H/4H/1D/1W context.
2. **Describe state** — estimate trend, volatility, momentum, liquidity proxies, market regime,
   data quality, and unusual conditions.
3. **Generate hypotheses** — continuation, reversal, range, breakout failure, or no-trade.
   Each hypothesis cites supporting and contradicting features/events.
4. **Challenge hypotheses** — seek disconfirming evidence; compare against no-trade; identify
   what observation would invalidate each scenario.
5. **Forecast** — estimate calibrated probabilities/distributions over the configured horizon,
   with uncertainty and out-of-distribution warnings.
6. **Evaluate actions** — compare long, short, and no-trade using expected net outcome after
   fees, slippage, risk limits, and model uncertainty. No direction is mandatory.
7. **Decide** — emit action, confidence, rationale, invalidation, risk budget, and expiry.
   If evidence is weak or data is stale, abstain.
8. **Record** — persist input/version hashes, hypotheses, probabilities, decision, and outcome.
9. **Learn** — score forecasts only after outcomes mature; classify errors and propose candidates.
10. **Review** — candidates require chronological validation, independent forward evaluation,
    and paper-forward gates before promotion.

## Decision contract

Every decision record should include symbol and timestamp; last fully closed candle timestamp
for each timeframe; data quality/freshness; detected regime and evidence; scenarios with
supporting and contradicting evidence; calibrated probabilities and uncertainty; chosen action
(long, short, or no_trade); expected net edge after costs; invalidation and maximum holding
horizon; risk budget and abstention reasons; model, feature, config, and experiment versions.

A confidence score is not a probability unless calibrated and verified. Missing or contradictory
inputs must reduce confidence or force abstention.

## Separation of cognition and execution

- Reasoning/forecast layer proposes and explains decisions.
- A deterministic risk governor independently checks limits and can veto every proposal.
- Paper executor only simulates accepted decisions and records hypothetical fills/costs.
- No live-order adapter, exchange trading credential, or path to real execution.
- Telegram Mini App displays evidence and decision records; it does not make decisions.

## Learning from expert methods

Expert playbooks are optional evidence and hypothesis sources. The system may extract reusable
ideas, but must independently test them and may reject them. No expert rule can bypass the
decision cycle, risk governor, or promotion gates.

## Anti-overfitting and self-correction

- Never train on outcomes that were not yet known at decision time.
- Keep the historical holdout already consumed; do not retune against it.
- Use walk-forward and fresh prospective paper data for new claims.
- Track calibration, net expectancy, drawdown, turnover, abstention quality, and regime-specific
  performance—not accuracy alone.
- Record losing and skipped opportunities; do not selectively remember only successful examples.
- Retain failed experiments with reasons; they cannot silently rewrite the champion.
- Self-modification is limited to proposing versioned candidates; deployment requires gates
  and auditability.

## Operating boundary

Scope remains GRAMUSDT only, OKX public market data, 15m primary decisions, multi-timeframe
closed-candle context, research and paper simulation only. This engine does not promise profits
and must prefer no_trade over unsupported certainty.
