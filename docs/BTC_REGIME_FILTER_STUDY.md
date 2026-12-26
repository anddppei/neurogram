# BTC Regime Filter Study

This is a separate, research-only diagnostic for the GRAMUSDT 15m project. BTC-USDT-SWAP is an exogenous market-context instrument only; it is never traded.

## Purpose

The GRAM-only vs GRAM+BTC GRU comparison did not support adding BTC features to the GRU. This experiment asks a narrower question: can a small, fixed BTC stress gate identify periods when one-hour GRAM long exposure has unusually poor forward outcomes?

It does not train a model, read or tune against the retired historical holdout, change the deployed model, or enable orders.

## Frozen rules

At each closed 15m decision candle, use BTC information available through that candle:

- Downside shock: BTC return over 4 bars (1h) is at or below -1.0%, or return over 16 bars (4h) is at or below -2.0%.
- Volatility stress: 20-bar BTC return volatility is above the prior-only rolling 30-day 90th percentile. At least 7 days of history are required. The percentile threshold is shifted by one bar so the current volatility does not influence its own threshold.
- Combined gate: abstain from a GRAM long exposure when either condition is true.

No thresholds are optimized. GRAMUSDT remains the only target instrument.

## Evaluation

The workflow verifies the paired snapshot hashes and identity, then excludes the original validation and consumed historical holdout partitions before constructing signals or forward returns.

Two complementary views are reported:

1. Event study: next-hour GRAM return distribution after BTC stress vs calm observations.
2. Non-overlapping hourly paper diagnostic: compare an always-long GRAM exposure with the same fixed schedule gated by BTC stress. Signals are computed after a closed BTC candle; GRAM entry is at the next 15m candle open and exit is at the close four bars after the decision candle. Decisions occur every four 15m bars; round-trip fee and slippage assumptions come from the project config.

Three chronological diagnostic folds are reported. Because these folds remain inside the original first 70% training partition and the hourly positions are a deliberately simple diagnostic, they are not independent out-of-sample proof or a GRU signal backtest.

## Run

Use the manual GitHub Actions workflow **BTC Regime Filter Study** and keep context_run_id=51917939909 for the frozen paired OKX snapshot.

The output artifact contains btc_regime_study.json and regime_manifest.json.

All outputs must retain these flags: paper_only=true, btc_is_traded=false, real_orders_enabled=false, champion_activated=false, historical_holdout_accessed=false.
