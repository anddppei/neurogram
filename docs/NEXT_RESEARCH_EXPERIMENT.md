# Next Research Experiment: GRAMUSDT Feature-Group Ablation

## Status

Implemented in `src/neurogram/training.py`. The next GRAMUSDT research workflow will execute this comparison. Until that workflow completes, no variant results are claimed. The historical holdout is retired and must remain untouched.

## Question

The current GRAMUSDT 15m experiment uses 103 features. Its GRU selected epoch 1 in all three expanding walk-forward folds, while later training epochs reduced training loss and worsened validation loss. Existing inference-time zeroing diagnostics show mixed, fold-dependent sensitivity to multi-timeframe inputs. They do not establish whether a feature group improves out-of-sample performance after retraining.

The next experiment must answer whether simpler, pre-defined feature sets generalize better than the full feature set.

## Pre-registered variants

The runner now trains each available variant independently on the same chronological folds. Variants with no corresponding timeframe columns are omitted and are not represented as measured evidence:

1. `base_15m`: 15m technical and mathematical features only.
2. `fast_context`: base plus 1m and 5m context.
3. `intraday_context`: base plus 1H and 4H context.
4. `slow_context`: base plus 1D and 1W context.
5. `full_context`: all currently available feature groups. This remains the legacy `walk_forward` report field for compatibility.

News remains neutral/unavailable unless a point-in-time event dataset with provenance is explicitly supplied. Do not silently substitute synthetic news.

## Fair-comparison rules

- Use the existing three expanding, chronological, purged folds inside the training partition.
- Keep the historical holdout retired; do not load it, score it, or use it for decisions.
- Fit a separate scaler using only each fold's training-era feature rows.
- Keep labels, horizon, fees, slippage, sequence length, seed, optimizer, model size, batch size, patience, and epoch cap identical across variants.
- Keep the paper decision threshold fixed at the configured 0.60 for this comparison. Do not optimize thresholds per variant or fold.
- Use the same non-overlapping paper-position simulation and identical candle ranges for all variants.
- Record missing or unavailable timeframe groups explicitly. Do not silently treat absent data as measured evidence.
- Save the exact feature names, data hashes, config hash, code SHA, fold boundaries, best epoch, train/validation losses, classification metrics, and paper metrics for every variant.
- Run at least three fixed seeds only after the single-seed comparison is operational and affordable; report dispersion, not just the best seed.

## Evaluation and interpretation

Compare each variant on every fold using net return after costs, profit factor, maximum drawdown, trade count, classification metrics, and validation loss. Report fold-by-fold results and aggregate distributions. Do not rank variants solely by accuracy or by one profitable fold.

A feature group is considered useful only when its retrained variant improves results consistently across folds without relying on a sharp increase in drawdown or an unacceptably small trade sample. If results are mixed, classify the evidence as inconclusive and retain the simpler variant only as a research hypothesis.

## Promotion boundary

This experiment is diagnostic only. It cannot consume the retired holdout, authorize a Champion, enable exchange execution, or establish profitability. Any promising variant must first pass the existing validation gates and then accumulate independent prospective paper-forward evidence. Real orders remain disabled.

## Implementation details

The research artifact now includes `feature_variant_comparison` with each variant's feature names, feature count, timeframe groups, fold-local scaler metadata, best epoch, train/validation losses, generalization gap, classification metrics, and fixed-threshold paper metrics for both GRU and logistic baseline. The `walk_forward` field continues to expose the full-context result for existing consumers.

The base 15m variant deliberately excludes news and fused summary-score columns; it contains the underlying 15m technical and mathematical inputs. The full-context variant retains every currently constructed feature. Unavailable timeframe groups are omitted rather than silently treated as evidence. All variants use the configured fixed threshold and identical fold boundaries; the comparison does not select a winner or alter the production candidate gate.


## Probability-quality diagnostics

The classification report now includes proper probability scores and a fixed-bin reliability summary in addition to thresholded accuracy, precision, recall, and F1:

- Brier score: mean squared error between predicted probability and binary outcome; lower is better.
- Log loss: negative log likelihood of the observed binary outcomes; lower is better and confident wrong predictions are penalized strongly.
- Expected calibration error (ECE): count-weighted absolute difference between mean predicted probability and observed positive frequency across ten equal-width bins.
- Calibration-bin records: bin boundaries, sample count, mean predicted probability, and observed positive rate.

These are descriptive diagnostics only. They do not optimize the decision threshold, alter model weights, or authorize model promotion. Calibration bins with very few observations are noisy and must be interpreted alongside their counts and fold-by-fold results. Never calculate or tune calibration on the retired historical holdout; use only the already-defined chronological validation folds and later prospective paper-forward observations. The same metrics are emitted for GRU and logistic-baseline classification reports so probability quality can be compared on the same labeled samples.


## Execution-price realism correction (2026-12-26)

The feature-variant and model-complexity paper metrics must model a decision made
after the signal candle has closed. The executable entry is therefore the next
15m candle open, and the fixed-horizon exit is the close of the target candle.
The metric records this execution model explicitly. This is distinct from the
close-to-close label used to train the classifier: the label remains unchanged,
while paper returns include the next-open gap and realistic entry price. Do not
compare new next-open metrics directly with older close-to-close paper metrics
as if they were measured under the same execution assumptions.

This correction is diagnostic only. It does not change model weights, candidate
selection, inference behavior, forecasts, or order permissions.
