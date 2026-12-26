# BTC Market Context — research-only protocol

## Scope and invariants

- GRAMUSDT remains the only target, label, strategy and hypothetical paper-trading instrument.
- BTC-USDT-SWAP is exogenous context only. No BTC positions, orders, portfolio allocation or strategy are created.
- Both sources use closed OKX 15m candles and UTC open timestamps.
- The existing GRU-16 inference path is not changed by this experiment.
- The previously consumed historical holdout remains retired.

## Reproducible dataset

Run \`neurogram btc-context-data --days 190 --output artifacts/datasets/gram-btc-context\` or manually dispatch the **BTC Context Dataset** GitHub Actions workflow. The artifact contains:

- \`gram_15m.csv\` — target instrument candles;
- \`btc_15m.csv\` — BTC context candles;
- \`btc_context_features.csv\` — causal context features aligned to GRAM timestamps;
- \`manifest.json\` — coverage, timestamp matching, scope flags and SHA-256 checksums.

The workflow only downloads and snapshots data. It does not train a model, evaluate a trading strategy, activate a candidate or access the retired holdout.

## Features

- BTC returns over 1, 4 and 16 bars;
- BTC 20-bar return volatility;
- log-volume change;
- 96-bar drawdown from rolling high;
- BTC 1-bar return lags of 1–4 bars;
- rolling GRAM/BTC return correlation and beta over 4, 16 and 96 bars.

A timestamp must match exactly. Missing BTC candles remain missing; there is no forward-fill, interpolation or silent timestamp shifting. Internal BTC gaps are restored as missing 15m slots before return calculation, preventing multi-bar moves from being mislabelled as one-bar returns. GRAM bars must be strictly chronological and contiguous.

## Evaluation protocol

1. Preserve the paired snapshot and its checksums as an immutable input.
2. Compare a frozen GRAM-only baseline with an otherwise identical GRAM+BTC-context model.
3. Use identical chronological folds, train-only scalers, purging at the four-bar target horizon, and fees/slippage in paper simulation.
4. Report results by BTC regime (up/down/sideways/high-volatility), including sample counts, calibration, net return, drawdown and turnover.
5. Accept BTC context only if it improves multiple untouched chronological evaluation windows and prospective paper-forward observations. In-sample correlation is not evidence of predictive value.

No model comparison or performance claim is made by the data snapshot step.
