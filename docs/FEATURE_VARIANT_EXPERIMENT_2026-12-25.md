# Feature-variant research results — 2026-12-25

## Run identity and scope

- Workflow run: `51715149988`
- Run ID: `gramusdt-15m-okx-20261225T031548Z`
- Code SHA: `7b197d87c4cb87e34c527d85e860844e69b64f06`
- Instrument: OKX `GRAM-USDT-SWAP` (project symbol `GRAMUSDT`)
- Decision timeframe: `15m`; forecast horizon: 4 bars
- Requested history: 190 days; 15m coverage: 189.979 days (99.99%)
- Paper-only: true; champion activated: false
- Feature comparison threshold: fixed config value `0.60` for every variant and fold.
- Scaler: independently fit on each fold's training era.
- Historical holdout: not evaluated; already consumed and retired.

All seven retained candle CSVs (1m, 5m, 15m, 1H, 4H, 1D, 1W) were SHA-256 verified against `run_manifest.json`. The 1W source history is partial (175 days of the requested 190); do not describe it as complete. The news feed was unavailable and neutral, with zero news events.

## Retrained feature-variant comparison

Each variant was retrained independently on the same three chronological folds. Costs were included. The table reports GRU paper metrics at the fixed 0.60 threshold.

| Variant | Features | Trades (all folds) | Fold net-return sum* | Positive folds | Mean fold PF |
|---|---:|---:|---:|---:|---:|
| base_15m | 17 | 349 | -24.67% | 1/3 | 0.853 |
| fast_context (1m/5m) | 41 | 471 | -28.18% | 1/3 | 0.896 |
| intraday_context (1H/4H) | 41 | 494 | -34.12% | 0/3 | 0.810 |
| slow_context (1D/1W) | 41 | 627 | -45.52% | 0/3 | 0.765 |
| full_context | 103 | 601 | -30.38% | 0/3 | 0.819 |

*Arithmetic sum of the three separately compounded fold returns. This is a comparison summary, not a single continuous portfolio return; folds are independent evaluation windows.

The logistic baseline was also negative in every variant by the same fold-return-sum summary:
- base_15m: -25.44% (0/3 positive folds)
- fast_context: -51.66% (0/3)
- intraday_context: -27.77% (0/3)
- slow_context: -74.15% (0/3)
- full_context: -99.54% (0/3)

## Interpretation and guardrails

1. No variant demonstrates a repeatable positive after-cost edge across folds. No Champion selection or promotion is justified.
2. `base_15m` is the least negative GRU variant in this run. This is a research lead only, not evidence of profitability.
3. Adding more timeframes did not improve the aggregate result. The slow-context and full-context variants were particularly weak.
4. Classification accuracy is not a substitute for tradable performance; decisions must be judged after fees/slippage, drawdown, trade count, and stability.
5. The top-level validation-only threshold search separately selected 0.70 (70 validation trades; +10.44% validation net return; PF 1.421; 8.17% max drawdown). This is an in-sample validation result, not an independent confirmation. The feature-variant comparison did **not** use 0.70; it used the preregistered fixed config threshold 0.60.
6. Candidate gate remains blocked because the historical holdout is consumed. The holdout was not reopened or used to select a variant.

## Next experiment

Keep the scope at GRAMUSDT 15m and do not change the threshold based on this run. Prioritize a preregistered, lower-complexity 15m-only model comparison (regularized linear baseline versus a smaller/regularized GRU), with identical chronological folds, training-only scaling, costs, and fixed threshold. Report calibration and regime-stratified stability as diagnostics, not as post-hoc selection criteria. Any promising candidate must then earn prospective paper-forward evidence before promotion.
