# Paper Decision Pipeline

The adapter-neutral orchestration entry point is
`neurogram.pipeline.evaluate_paper_decision`.

## Order of evaluation

1. Evaluate the independent risk snapshot with `risk.evaluate_risk`.
2. Deep-copy the decision snapshot and replace any caller-supplied
   `risk_governor` field with the actual risk result.
3. Evaluate evidence and scenarios with `decision.decide`.
4. Return a combined audit packet. Approval requires both gates to approve.

A caller cannot make a rejected risk state appear approved by supplying a
forged risk-governor object in the forecast packet.

## Safety boundary

- Fixed to GRAMUSDT and the existing 15m decision contract.
- Fail-closed when risk or decision evidence is missing or invalid.
- Output is observational/paper-only.
- `execution_enabled` is always false.
- No exchange client, credentials, order placement, persistence, scheduler,
  or network access exists in this module.
- The module does not claim that a forecast has been created or settled.
- Deployment adapters must preserve the independent risk result and must not
  add a live execution path.

## Tests

`tests/test_pipeline.py` checks successful composition, risk veto, missing
risk state, symbol restriction, and resistance to forged caller approval.


## Shadow forecast bridge

`evaluate_and_create_shadow_forecast` composes the decision pipeline with
`shadow.create_forecast`. It creates a pending 15m shadow record only when
both the independent risk gate and decision gate approve. Vetoed or abstaining
decisions create no directional forecast.

The bridge takes the LONG scenario probability as P(up), retaining the actual
LONG and SHORT scenario probabilities rather than assuming they are exact
complements. It carries the selected scenario horizon into the shadow record
and verifies that the shadow direction agrees with the approved action.

The returned record is an in-memory value only. Durable storage, scheduling,
and later settlement from closed OKX candles still require a separately
implemented deployment adapter. No claim of live monitoring or persistent
logging is made.
