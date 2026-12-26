# BTC Market Context — research-only specification

## Scope and invariants

- GRAMUSDT remains the only target, label, strategy and hypothetical paper-trading instrument.
- BTC-USDT-SWAP is an exogenous context series only; no BTC strategy, positions, orders or portfolio allocation are introduced.
- Both series use closed OKX 15m candles and UTC open timestamps.
- BTC context is experimental and must not alter the deployed GRU-16 candidate or its inference path.
- Historical holdout already consumed by prior experiments remains retired. No retuning against it.

## Candidate context features

The isolated module `neurogram.btc_context` downloads public BTC-USDT-SWAP candles and creates features on the GRAM candle index:

- BTC returns over 1, 4 and 16 bars;
- BTC 20-bar return volatility;
- log-volume change;
- 96-bar drawdown from rolling high;
- BTC 1-bar return lags of 1–4 bars;
- rolling GRAM/BTC return correlation and beta over 4, 16 and 96 bars.

A timestamp must match exactly. Missing BTC candles remain missing; there is no forward-fill, interpolation or silent timestamp shifting. Feature values use only the BTC candle at or before the GRAM candle close and past observations.

## Evaluation protocol

1. Download one immutable paired dataset and save both raw series plus checksums and coverage metadata.
2. Validate 15m cadence, duplicate timestamps, gaps, closed-candle status and timezone.
3. Compare a frozen GRAM-only baseline with an otherwise identical GRAM+BTC-context model.
4. Use identical chronological folds, scaler fit on train only, purging at the four-bar target horizon, and fees/slippage in paper simulation.
5. Report results by BTC regime (up/down/sideways/high-volatility), including sample counts, calibration, net return, drawdown and turnover.
6. Accept BTC context only if it improves multiple untouched chronological evaluation windows and then prospective paper-forward observations. In-sample correlation is not evidence of predictive value.

## Safety

This module is not imported by the production inference task, does not create forecasts, cannot place orders and does not change model activation flags. BTC remains context data, not a second traded asset.
