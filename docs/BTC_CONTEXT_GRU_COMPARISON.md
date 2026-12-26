# Paired GRAM-only vs GRAM + BTC experiment

Run the isolated paper comparison with:

```bash
neurogram btc-context-compare \
  --dataset artifacts/datasets/gram-btc-context \
  --output artifacts/btc-context-comparison \
  --seed 42
```

The manual GitHub Actions workflow `BTC Context GRU Comparison` downloads the immutable
paired BTC context artifact from the supplied successful dataset workflow run ID and
executes the same command.

## Pre-registered protocol

- Target: GRAMUSDT 15m only. BTC-USDT-SWAP is exogenous context, never traded.
- Baseline: 17 frozen GRAM 15m features.
- Enhanced: the same 17 GRAM features plus all 16 pre-registered BTC context features.
- Both use the same compact GRU-16, sequence length 64, seed, label horizon, costs,
  three expanding chronological folds, and fixed probability threshold 0.60.
- Scalers are fitted independently on each fold's training era.
- The original validation and consumed historical holdout partitions are excluded
  before feature engineering and label generation. The folds live only inside the
  original first 70% training partition.
- Training labels are horizon-purged at fold boundaries. Neutral labels remain in
  feature sequences but are not used as supervised targets.
- No threshold tuning, candidate promotion, forecast creation, deployment, or live
  orders are performed.

## Interpretation

This is an internal paired walk-forward research comparison, not an independent
out-of-sample deployment test. A single positive fold or improved classification
accuracy is insufficient. Compare fold-by-fold after-cost paper returns, profit
factor, drawdown, trade counts, and consistency. Any apparent advantage must later
be confirmed on genuinely prospective paper-forward observations before a model
can be considered for promotion.
