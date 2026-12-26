import numpy as np
import pandas as pd

from neurogram.candle_ablation import _make_feature_sets, run_candle_structure_ablation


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


def test_candle_features_are_causal_and_have_expected_columns():
    frame = _candles(240)
    base, extended = _make_feature_sets(frame)
    assert list(extended.columns[:len(base.columns)]) == list(base.columns)
    assert set(extended.columns[len(base.columns):]) == {
        "candle_body_pct",
        "candle_range_pct",
        "candle_close_location",
        "upper_wick_pct",
        "lower_wick_pct",
        "volume_zscore_96",
    }

    changed_future = frame.copy()
    changed_future.loc[200:, "close"] *= 1.2
    changed_future.loc[200:, "high"] *= 1.2
    changed_future.loc[200:, "low"] *= 1.2
    changed_future.loc[200:, "open"] *= 1.2
    _, changed = _make_feature_sets(changed_future)
    pd.testing.assert_frame_equal(
        extended.iloc[:200].reset_index(drop=True),
        changed.iloc[:200].reset_index(drop=True),
    )


def test_candle_structure_ablation_is_paper_only_and_excludes_tail(tmp_path):
    source = tmp_path / "gram.csv"
    _candles().to_csv(source, index=False)
    report = run_candle_structure_ablation(
        str(source), str(tmp_path / "ablation")
    )

    assert report["symbol"] == "GRAMUSDT"
    assert report["data"]["total_source_rows"] == 3600
    assert report["data"]["pre_holdout_rows_before_feature_engineering"] == 2520
    assert report["data"]["excluded_validation_and_retired_holdout_rows"] == 1080
    assert report["protocol"]["retired_holdout_access"] is False
    assert report["protocol"]["hyperparameter_tuning"] is False
    assert report["protocol"]["extended_features_are_causal_at_candle_close"] is True
    assert report["safety"]["paper_only"] is True
    assert report["safety"]["real_orders_enabled"] is False
    assert report["safety"]["champion_activated"] is False
    assert set(report["results"]) == {
        "base_features", "base_plus_candle_structure"
    }
    for result in report["results"].values():
        assert result["fold_count"] == 3
        assert len(result["folds"]) == 3
        assert result["total_trades"] >= 0
    assert (tmp_path / "ablation" / "candle_structure_ablation.json").is_file()
    assert (tmp_path / "ablation" / "study_manifest.json").is_file()
