# GRAMUSDT feature-group ablation — 2026-12-25

## Run identity

- GitHub Actions run: [51763777490](https://github.com/anddppei/neurogram/actions/runs/51763777490)
- Research run ID: `gramusdt-15m-okx-20261225T093625Z`
- Source commit: `4c366a7a6133a5c8b9e9132973baf8c1cee9f39e`
- Artifact: `neurogram-gramusdt-51763777490`
- Artifact SHA-256: `012d9c0e8893cc2d9bd9c7d54ce874c05d5d917cbed332b8a3802a6abdb1874a`

## Data and protocol

- Instrument: OKX `GRAM-USDT-SWAP`; project symbol: `GRAMUSDT`.
- Primary interval: 15m; 18,239 candles; 189.979 days of 190 requested.
- Chronological walk-forward: 3 folds; fold-local scalers.
- Feature comparison threshold: fixed at 0.60; no per-variant or per-fold optimization.
- Historical holdout: not accessed; remains retired.
- All runs are diagnostics only. No Champion promotion.

Weekly data is partial: 175 of 190 requested days (92.11%). News feed unavailable and neutral; no news events were ingested.

## GRU results by fold

Returns are net of configured fees/slippage. Drawdown is maximum drawdown.

| Variant | Features | Fold 1 return / PF / DD | Fold 2 return / PF / DD | Fold 3 return / PF / DD |
|---|---:|---:|---:|---:|
| base_15m | 17 | -7.20% / 0.882 / 20.69% | +3.02% / 1.378 / 2.76% | +1.69% / 1.104 / 8.63% |
| fast_context (1m+5m) | 41 | -13.28% / 0.822 / 19.95% | -1.01% / 0.819 / 3.65% | -7.13% / 0.875 / 11.07% |
| intraday_context (1H+4H) | 41 | -25.77% / 0.551 / 28.41% | +2.96% / 1.300 / 4.19% | -13.76% / 0.728 / 13.96% |
| slow_context (1D+1W) | 41 | -6.08% / 0.938 / 22.61% | -13.25% / 0.612 / 16.40% | -12.01% / 0.819 / 14.69% |
| full_context | 103 | -11.48% / 0.872 / 28.79% | -9.71% / 0.765 / 15.14% | -26.59% / 0.684 / 26.77% |

## Interpretation

- `base_15m` is the only variant with two positive folds, but fold 1 is materially negative. This is a research lead, not evidence of a durable edge.
- Fast, intraday, slow, and full-context variants did not show consistent positive net returns.
- Classification accuracy is not a sufficient selection criterion. Results must be judged by net-of-cost returns, profit factor, drawdown, trade count, and fold stability.
- Inference-time feature ablation from the legacy report is not causal evidence; the retrained feature-group comparison above is the relevant experiment.
- No variant is promoted or selected as Champion.

## Candidate and safety

A compact 17-feature GRU-16 candidate was exported for research. Candidate gate remains `blocked_consumed_holdout`; threshold is not validated; forecast creation is disabled; real orders are disabled; Champion is not activated.

## Next experiment

1. Keep the 17-feature 15m set as the primary research hypothesis, not as a production winner.
2. Run a pre-registered multi-seed robustness comparison (at least three fixed seeds) for base_15m and the logistic baseline, keeping folds, threshold, fees, slippage, and all other settings identical.
3. Continue prospective paper-forward observation on closed GRAMUSDT 15m candles. Do not tune against the retired holdout.
4. Only consider further complexity if it improves fold/seed consistency without unacceptable drawdown or too few trades.
