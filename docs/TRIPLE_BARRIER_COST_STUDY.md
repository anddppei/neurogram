# GRAMUSDT Triple Barrier and Cost-Aware Study

This is an isolated, manual research experiment. It does not change the deployed
GRU candidate, TGCloud Paper runtime, forecast creation, or trading configuration.

## Scope and safety

- Target: GRAMUSDT only, OKX, 15-minute candles.
- Research/Paper only; real orders are disabled.
- The source dataset is cut to its first 70% **before** feature construction and
  label generation. The remaining 30% (the prior validation partition and the
  retired historical holdout) is not inspected.
- Three expanding chronological folds are evaluated within that first 70%.
  Training labels are purged by four bars before each validation boundary.
- No threshold tuning, champion selection, deployment, or live trading.

## Experiments

The same 10 base GRAM 15m features and fold-local multinomial LogisticRegression
(C=0.1) are used for both target definitions:

1. **Fixed horizon** — decision after candle close, enter at the next candle
   open, exit at the close four candles later. Labels are long / neutral / short
   using a fixed hurdle equal to round-trip fees and slippage.
2. **Triple Barrier** — same next-open entry, upper and lower barriers at
   1.25 × ATR(14) known at decision time, and a four-candle vertical barrier.
   The first barrier touched determines direction. If both barriers are touched
   within one 15-minute candle, the event is labelled neutral because intrabar
   ordering is unknown at this resolution. Timeout events are neutral.

Each label set is evaluated with two fixed execution policies:

- **Fixed probability gate:** trade the most likely directional class only if
  its probability is at least 0.60 and exceeds neutral probability.
- **Cost-aware gate:** trade only when the directional probability advantage
  multiplied by a reward scale estimated from the training fold exceeds
  round-trip costs plus a 25% uncertainty margin. Timeout/neutral probability
  contributes zero expected payoff. The reward scale is the training-fold
  median absolute realized target return; it is never estimated from validation.

All paper returns deduct 0.14% round-trip costs (0.05% fee + 0.02% slippage per
side). Trades are non-overlapping over the four-bar horizon.

## Running

The workflow can be started manually from

`Actions → GRAMUSDT Triple Barrier and Cost-Aware Paper Study → Run workflow`

It also runs when the isolated study module or this workflow file is changed on
`main`. This path-scoped trigger makes the first post-merge run automatic,
without retraining on unrelated commits. It downloads closed OKX GRAMUSDT 15m
candles, runs
`neurogram triple-barrier-study`, and uploads JSON reports for 90 days.

## Interpretation

This is a first controlled label/gating ablation, not a production model
candidate. Compare fold-by-fold net returns, trade count, profit factor,
drawdown, and stability. A reduction in trades alone is not evidence of an
edge. A positive median across three internal folds is still not independent
out-of-sample proof. Do not select settings by repeatedly inspecting these
folds; future validation requires new prospective paper-forward observations.
