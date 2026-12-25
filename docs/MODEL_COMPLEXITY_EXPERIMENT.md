# GRAMUSDT 15m model-complexity experiment

## Scope

This experiment is restricted to GRAMUSDT, OKX source data, 15m decisions, and the existing four-bar label horizon. It uses only the pre-registered `base_15m` feature group. Multi-timeframe, news, and fusion-summary features are excluded from this comparison.

## Models

Two GRU configurations are retrained independently on identical chronological folds:

| Variant | Hidden size | Dropout | AdamW weight decay |
|---|---:|---:|---:|
| reference_gru_64 | 64 | 0.20 | 0.01 |
| compact_gru_16 | 16 | 0.35 | 0.05 |

Each variant is compared with the same fold-local logistic regression baseline (`C=0.1`). The logistic baseline is identical across the two variants; it is not separately optimized per fold or variant.

## Fixed evaluation protocol

- Same expanding, purged chronological folds for both variants.
- Same seed schedule, training data boundaries, label horizon, and feature columns.
- StandardScaler is fit only on each fold's training-era observations.
- Fixed paper decision threshold: 0.60.
- Fees and slippage remain enabled.
- All decision bars are included in paper simulation, not only non-neutral labeled bars.
- Historical holdout is not read, scored, or used for selection.
- No automatic winner selection and no Champion promotion.

The run metadata is written to `experiment.json` under `model_complexity_comparison`, including fold-level classification and after-cost paper metrics, model settings, and feature names.

## Interpretation

Compare each fold independently and assess after-cost net return, profit factor, drawdown, trade count, validation loss, and generalization gap. Do not select a model from a single positive fold or from classification accuracy alone. The result is exploratory model research, not a live-trading authorization. Any candidate must earn prospective paper-forward evidence; real orders remain disabled.
