# GRAMUSDT XGBoost and CatBoost Benchmark

An isolated comparison of fixed tree models against the existing LogisticRegression
baseline. It does not alter GRU-16, TGCloud Paper runtime, forecast creation, or
trading configuration.

## Scope and safeguards

- GRAMUSDT only, OKX, 15-minute candles.
- Research/Paper only; real orders are disabled.
- The CSV is cut to its first 70% before feature engineering and label construction.
  The final 30%, including validation and the retired historical holdout, is excluded.
- Three expanding chronological folds with a four-bar purge.
- Same 10 GRAM features, fixed-horizon labels, execution costs, and 0.60
  probability gate for every model.
- No hyperparameter search, threshold tuning, champion selection, deployment,
  or live trading.

## Models

- LogisticRegression C=0.1 with fold-local StandardScaler (reference baseline).
- XGBoost: 160 trees, depth 3, learning rate 0.03, subsample/column sample 0.8,
  L2 regularization 5, seed 42.
- CatBoost: 160 iterations, depth 4, learning rate 0.03, L2 regularization 5,
  seed 42.

Tree libraries are optional dependencies under `.[ml]`. All model settings
are fixed before evaluation. Reports include accuracy, multiclass log loss,
multiclass Brier score, net paper return, trade count, profit factor, and
drawdown by fold.

## Run

```bash
pip install -e ".[dev,ml]"
neurogram data download --days 190 --source okx
neurogram tree-model-benchmark --data data/gramusdt_15m.csv
```

The GitHub Actions workflow runs automatically when its isolated benchmark
module or workflow file changes on main, and can also be started manually.
It uploads a JSON report and manifest for 90 days.

## Interpretation

The three folds are internal chronological research splits, not independent
out-of-sample proof. Do not select or tune a champion from these same folds.
A better classification score is not sufficient: net returns after costs,
trade count, drawdown, and consistency must also improve. Any promising result
requires prospective paper-forward validation before any production decision.
