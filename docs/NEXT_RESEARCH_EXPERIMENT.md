# Next Research Experiment: GRAMUSDT Feature-Group Ablation

## Status

Planned research protocol. This document does not claim that any variant has been trained or validated. The historical holdout is retired and must remain untouched.

## Question

The current GRAMUSDT 15m experiment uses 103 features. Its GRU selected epoch 1 in all three expanding walk-forward folds, while later training epochs reduced training loss and worsened validation loss. Existing inference-time zeroing diagnostics show mixed, fold-dependent sensitivity to multi-timeframe inputs. They do not establish whether a feature group improves out-of-sample performance after retraining.

The next experiment must answer whether simpler, pre-defined feature sets generalize better than the full feature set.

## Pre-registered variants

Train each variant independently on the same chronological folds:

1. `base_15m`: 15m technical and mathematical features only.
2. `fast_context`: base plus 1m and 5m context.
3. `intraday_context`: base plus 1H and 4H context.
4. `slow_context`: base plus 1D and 1W context.
5. `full_context`: all currently available feature groups.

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
