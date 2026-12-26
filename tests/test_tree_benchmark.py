import numpy as np
import pandas as pd
import pytest

from neurogram.tree_benchmark import _aligned_probabilities, run_tree_model_benchmark


class _FakeModel:
    classes_ = np.array([2, 0, 1])

    def predict_proba(self, x):
        return np.tile([0.2, 0.3, 0.5], (len(x), 1))


def _candles(rows=3600):
    rng = np.random.default_rng(20261226)
    returns = rng.normal(0.0, 0.0018, rows)
    close = 1.5 * np.exp(np.cumsum(returns))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0.0002, 0.0015, rows))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.0002, 0.0015, rows))
    return pd.DataFrame({
        "open_time": pd.date_range("2026-01-01", periods=rows, freq="15min", tz="UTC"),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": rng.lognormal(5, 0.5, rows),
    })


def test_probabilities_are_aligned_to_short_neutral_long():
    result = _aligned_probabilities(_FakeModel(), np.zeros((2, 1)))
    assert np.allclose(result[0], [0.3, 0.5, 0.2])


def test_tree_benchmark_is_chronological_paper_only_and_excludes_tail(tmp_path):
    pytest.importorskip("xgboost")
    pytest.importorskip("catboost")
    source = tmp_path / "gram.csv"
    frame = _candles()
    frame.to_csv(source, index=False)
    result = run_tree_model_benchmark(str(source), str(tmp_path / "benchmark"))

    assert result["symbol"] == "GRAMUSDT"
    assert result["data"]["total_source_rows"] == 3600
    assert result["data"]["pre_holdout_rows_before_feature_engineering"] == 2520
    assert result["data"]["excluded_validation_and_retired_holdout_rows"] == 1080
    assert result["protocol"]["retired_holdout_access"] is False
    assert result["protocol"]["hyperparameter_tuning"] is False
    assert result["protocol"]["same_features_and_folds"] is True
    assert result["safety"]["paper_only"] is True
    assert result["safety"]["real_orders_enabled"] is False
    assert result["safety"]["champion_activated"] is False
    assert set(result["results"]) == {
        "logistic_regression", "xgboost", "catboost",
    }
    for model in result["results"].values():
        assert model["fold_count"] == 3
        assert len(model["folds"]) == 3
        for fold in model["folds"]:
            assert fold["paper"]["trades"] >= 0
            assert 0 <= fold["accuracy"] <= 1
            assert fold["log_loss"] >= 0
    assert (tmp_path / "benchmark" / "tree_model_benchmark.json").is_file()
    assert (tmp_path / "benchmark" / "study_manifest.json").is_file()
