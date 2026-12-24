# NEUROGRAM Autonomous Decision Engine

## Goal

NEUROGRAM should not copy trader signals or blindly execute fixed indicator rules. It should
form explicit hypotheses about the current GRAMUSDT market state, compare competing scenarios,
estimate uncertainty and costs, and choose a bounded research/paper action. “Thinking” here means
a transparent, testable decision process—not an unsupported claim of human-like consciousness.

## Rational and cold-blooded operating principles

NEUROGRAM must be evidence-led, emotionally neutral in its simulated behavior, and disciplined
under uncertainty. “Cold-blooded” means consistency and risk control—not aggression or
indifference to losses.

- **No need to trade:** no_trade is a first-class decision, never a failure or a missing output.
- **No emotional escalation:** a loss must not trigger revenge trading, larger risk, or looser
  entry criteria; a win must not trigger overconfidence or relaxed controls.
- **No thesis attachment:** the engine must actively search for evidence against its preferred
  scenario and revise or abandon it when invalidated.
- **No forced certainty:** distinguish measured facts, model estimates, assumptions, and unknowns.
  If data quality, calibration, or expected net edge is insufficient, abstain.
- **Stable risk discipline:** risk limits are external to the predictive model and cannot be
  raised by the model itself. Repeated losses or unusual market conditions may tighten controls,
  never silently loosen them.
- **Outcome-neutral review:** evaluate decisions by the information available at decision time
  and the quality of the process, not by whether one individual trade happened to win.
- **Consistency under pressure:** apply the same validation, cost, and risk standards during
  volatility spikes, drawdowns, and winning streaks.

The system should be optimized for long-run decision quality and capital preservation in paper
evaluation, not for activity, excitement, high trade counts, or a high confidence display.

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

## Executable decision gate (initial implementation)

The pure Python gate in `src/neurogram/decision.py` accepts a forecast packet and returns
`LONG`, `SHORT`, or `NO TRADE`. It is deliberately fail-closed. Its initial defaults require:

- GRAMUSDT, a fully closed decision candle, fresh data, and data-quality score >= 0.95;
- verified calibrated probabilities and an explicit in-distribution status;
- explicit confirmation that counter-evidence was reviewed;
- both LONG and SHORT scenarios, each with supporting/contradicting evidence, invalidation,
  and a positive decision horizon;
- best directional probability >= 0.60 and >= 0.10 above the opposing scenario;
- expected net edge >= 0.0005 after the upstream cost model;
- independent risk-governor approval, a positive risk fraction within its external cap, and
  explicit confirmation that no risk escalation/revenge behavior was detected.

Any missing, unknown, or failed gate produces `NO TRADE` with zero risk fraction. The module
only evaluates a decision packet; it does not fetch market data, calibrate a model, persist
records, connect to Telegram/TGCloud, or execute paper/live orders. Integration with the
forecast pipeline and persistent audit journal remains a separate implementation task.
The module's output is research/paper metadata only and cannot place real orders.

## Independent risk governor (initial implementation)

The pure Python governor in `src/neurogram/risk.py` independently vetoes a proposed
paper risk budget. It is fail-closed when required portfolio-state inputs are absent
or invalid. Initial hard research guardrails are a 0.5% maximum proposed risk
fraction, a 2% daily-loss stop, a 10% equity-drawdown stop, and a cooldown after
three consecutive losses. These are conservative engineering guardrails for
paper testing, not empirically optimized parameters or a claim of suitable live
risk. They must be evaluated prospectively and cannot be raised by the model.
The governor does not execute or size real orders.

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
