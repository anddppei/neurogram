# Next Research Experiment: Three-Class GRU with Explicit Abstention

## Status

Pre-registered research design only. No model, production configuration, forecast path, or Paper runtime is changed by this document. The experiment must run only on GRAMUSDT 15m data and remain paper/research-only. The retired historical holdout must remain inaccessible.

## Why this is the next experiment

The 2026-12-27 nested walk-forward run (Research #103, code SHA `a5e5f1ea8fa698dc17e398f2dbad0b9f9b2a3d5e`) shows that the binary GRU is not stable across market eras:

- Full-context GRU64 after-cost returns at the fixed 0.60 policy: -22.03%, -26.61%, and -9.73% across the three diagnostic folds.
- Base-15m GRU64: -23.57%, -11.04%, and -6.06%.
- Compact base-15m GRU16: -12.93%, -4.99%, and -9.45%. This is less negative on average, but still loses in every fold.
- In the existing binary target, neutral/low-magnitude outcomes are removed from training. At inference, the binary posterior is therefore conditional on the retained directional sample; it does not explicitly estimate the probability that a bar is neutral or not worth trading.

A separate three-class LogisticRegression study provides a weak hypothesis: fixed-horizon ternary labels produced positive after-cost fold returns with 15, 32, and 10 trades (57 total), while the triple-barrier variant produced zero trades in two folds and one in the third. The ternary study used a different source-data hash from Research #103 and is not an apples-to-apples comparison with the current GRU run. Its 57 trades are a small sample, it evaluated LogisticRegression rather than GRU, and the result is not independent OOS evidence. Treat it only as motivation for a fresh, controlled experiment—not as evidence that ternary labels are superior.

## Frozen experiment design

### Target and data boundary

- Target asset: GRAMUSDT / OKX `GRAM-USDT-SWAP`, 15-minute candles only.
- Use the existing first 70% research partition only.
- Exclude the validation tail and retired historical holdout before feature construction, label generation, or any statistics.
- Reuse the same three expanding chronological outer folds and purge the full four-bar forward label horizon at each boundary.
- Select epochs only on a separate chronological inner validation segment within each outer training fold. Purge inner training labels that cross the inner boundary. Fit every scaler on its corresponding training era only.
- Do not use outer folds for early stopping, threshold selection, calibration fitting, or hyperparameter selection.

### Models and targets

Run a controlled three-class comparison using the existing 17 base 15m technical/mathematical features:

1. Three-class compact GRU16, with fixed architecture and regularization matching the compact candidate (hidden size 16, dropout 0.35, weight decay 0.05).
2. Three-class multinomial LogisticRegression baseline, fit on exactly the same samples, folds, and features.

Use two pre-declared target variants as separate experiments:

- Fixed horizon: next-open entry, four-bar horizon; classes are up, neutral, and down. The neutral hurdle is the existing maximum of the configured neutral band and round-trip costs plus minimum net edge.
- Triple barrier: upper/lower barriers at the existing fixed 1.25 x decision-time ATR(14), four-bar vertical barrier, and ambiguous same-candle double touches labelled neutral and excluded from executable-return scoring.

Do not mix the two label definitions or pool their metrics.

### Frozen decision policy

For both models and both label variants:

- Long only when P(up) >= 0.60 and P(up) > P(neutral) and P(up) > P(down).
- Short only when P(down) >= 0.60 and P(down) > P(neutral) and P(down) > P(up).
- Otherwise abstain.
- No fold-specific or variant-specific threshold optimization.
- Also report a separate cost-aware expected-payoff gate using only reward/return scale estimated within the training fold. Do not tune its uncertainty margin on outer folds.

The probability threshold is an observation policy, not a validated production threshold. If class-weight correction is used, document and test the correction for all three classes.

### Reproducibility across random seeds

- Run the exact frozen experiment with seeds `42`, `123`, and `2026`.
- Download the GRAMUSDT 15m archive once per comparison run and reuse that exact CSV for all three seeds; do not independently download data per seed.
- Record the pre-holdout data SHA-256 in every report and require exact equality across seeds before comparing outcomes.
- Change only the random seed. Keep folds, features, labels, model architecture, optimizer, threshold, cost assumptions, and all other settings identical.
- Report every seed separately and summarize the distribution across seeds. Do not select the best seed, discard an unfavorable seed, or treat seed-averaged results as independent market observations.
- The three seeds are a limited reproducibility/sensitivity check, not three independent out-of-sample samples and not a promotion gate.

### Execution and reporting

- Decision after a 15m candle closes; enter at the next candle open; exit at the configured horizon or first barrier event, as applicable.
- Deduct configured round-trip fees and slippage.
- Keep trades non-overlapping over the four-bar horizon.
- Re-score the same decisions at 1.0x, 1.5x, and 2.0x baseline costs without refitting.
- Report every fold separately: trade count, abstention rate, net return, profit factor, max drawdown, win rate, calibration/Brier/log loss, confusion matrix, class frequencies, and the number of ambiguous barrier events.
- Report the full set of folds, including zero-trade folds. Never hide a zero-trade fold or treat zero return as evidence of profitability.
- Compare GRU16 against the multinomial linear baseline and a no-signal/always-flat reference. Accuracy alone must not select a model.

## Interpretation and stop rules

- A small number of positive trades is not enough. Treat fewer than 30 trades in a fold as low-sample evidence and do not infer stable profitability from it.
- A candidate is not promising if its apparent improvement comes only from abstaining almost always, one fold, or one label definition.
- If the GRU does not improve consistently over the same-fold linear baseline after costs, retain the linear model as a diagnostic comparator and do not increase neural complexity.
- If both models lose, stop model tuning and prioritize prospective paper observation, data quality, and execution-cost realism.
- These internal folds are now diagnostics and cannot become independent evidence after repeated inspection. Any promising result still requires a new prospective paper-forward period.
- Do not promote Champion, enable forecasts, enable real orders, or access the retired holdout.

## Expected outcome

This experiment tests a concrete failure mode in the current binary formulation: the model is forced to make directional decisions without explicitly learning a neutral state. It is designed to determine whether explicit abstention improves trade selectivity and after-cost stability, not to manufacture a profitable result.
