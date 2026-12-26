# GRAMUSDT Candle-Structure Feature Ablation

A controlled comparison of the existing compact GRAM feature set against a
predeclared extension using candle anatomy and rolling volume context.

## Scope and safeguards

- GRAMUSDT only, OKX, 15-minute candles.
- Research/Paper only. No forecasts, orders, production model changes, or champion activation.
- Source data is cut to its first 70% before feature engineering and label construction.
  The final 30%, including validation and the retired historical holdout, is excluded.
- Three expanding chronological folds with a four-bar purge.
- Fixed-horizon labels, next-open entry, four-bar close exit, and 0.14% round-trip costs.
- LogisticRegression C=0.1 with fold-local StandardScaler in both feature sets.
- Fixed 0.60 probability gate. No hyperparameter or threshold tuning.

## Feature ablation

The base set contains the existing ten features. The extension adds six causal
features available at the close of the current 15-minute candle:

- Candle body return.
- High-low range as a fraction of close.
- Close location within the candle range.
- Upper and lower wick fractions.
- 96-bar rolling z-score of log volume.

The rolling volume statistic includes the current completed candle and past
candles only. A unit test changes all future candles and verifies that earlier
feature rows remain unchanged.

## Interpretation

This is a feature ablation, not a model search. Compare fold-level net return
after costs, trade count, drawdown, and classification calibration. A feature
extension is not considered useful if it only increases trade count or wins
one fold. Internal historical folds are not independent out-of-sample proof;
any promising result requires prospective Paper-forward observation.
