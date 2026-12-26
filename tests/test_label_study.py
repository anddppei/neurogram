import numpy as np
import pandas as pd
import pytest

from neurogram.label_study import (
    build_triple_barrier_labels,
    run_triple_barrier_cost_study,
)


def _candles(rows=6000):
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


def test_triple_barrier_uses_next_open_and_conservative_double_touch():
    frame = pd.DataFrame({
        "open": [100, 100, 100, 100, 100, 100],
        "high": [100.1, 102, 100.1, 102, 100.1, 100.1],
        "low": [99.9, 99.9, 98, 98, 99.9, 99.9],
        "close": [100, 101, 99, 100, 100, 100],
    })
    labels = build_triple_barrier_labels(
        frame, pd.Series([0.01] * len(frame)), horizon=2, atr_multiplier=1.0,
    )
    assert labels.loc[0, "label"] == 1
    assert labels.loc[1, "label"] == -1
    assert labels.loc[2, "label"] == 0  # both barriers touched in one candle
    assert np.isnan(labels.loc[2, "gross_return"])  # ambiguous path is not scored
    assert labels.loc[3, "label"] == 0  # timeout


def test_triple_barrier_rejects_inconsistent_ohlc():
    frame = pd.DataFrame({
        "open": [100, 100, 100], "high": [99, 101, 101],
        "low": [98, 99, 99], "close": [100, 100, 100],
    })
    with pytest.raises(ValueError, match="inconsistent"):
        build_triple_barrier_labels(frame, pd.Series([0.01] * 3), horizon=1)


def test_cost_aware_study_is_chronological_paper_only_and_excludes_holdout(tmp_path):
    source = tmp_path / "gram.csv"
    _candles().to_csv(source, index=False)
    result = run_triple_barrier_cost_study(
        str(source), str(tmp_path / "study"),
    )
    assert result["symbol"] == "GRAMUSDT"
    assert result["data"]["total_source_rows"] == 6000
    assert result["data"]["pre_holdout_rows_before_feature_engineering"] == 4200
    assert result["data"]["excluded_validation_and_retired_holdout_rows"] == 1800
    assert result["protocol"]["retired_holdout_access"] is False
    assert result["protocol"]["purge_bars"] == 4
    assert result["protocol"]["threshold_tuning"] is False
    assert result["safety"]["paper_only"] is True
    assert result["safety"]["real_orders_enabled"] is False
    assert result["safety"]["champion_activated"] is False
    for target in ("fixed_horizon", "triple_barrier"):
        assert result["results"][target]["fold_count"] == 3
        assert len(result["results"][target]["folds"]) == 3
        for fold in result["results"][target]["folds"]:
            assert "fixed_threshold" in fold
            assert "cost_aware" in fold
            stress = fold["cost_sensitivity"]
            assert set(stress) == {"1.0x", "1.5x", "2.0x"}
            costs = [stress[key]["round_trip_cost_fraction"] for key in ("1.0x", "1.5x", "2.0x")]
            assert costs == sorted(costs)
            assert len({stress[key]["fixed_threshold"]["trades"] for key in stress}) == 1
        summary_stress = result["results"][target]["cost_sensitivity"]
        assert set(summary_stress) == {"1.0x", "1.5x", "2.0x"}
        assert summary_stress["2.0x"]["round_trip_cost_fraction"] == pytest.approx(
            2 * result["protocol"]["round_trip_cost_fraction"]
        )
    assert result["protocol"]["cost_stress_multipliers"] == [1.0, 1.5, 2.0]
    assert (tmp_path / "study" / "triple_barrier_cost_study.json").is_file()
    assert (tmp_path / "study" / "study_manifest.json").is_file()


def test_study_rejects_gapped_15m_candles(tmp_path):
    source = tmp_path / "gram.csv"
    frame = _candles(3000)
    frame.loc[100, "open_time"] += pd.Timedelta(minutes=5)
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="contiguous 15m"):
        run_triple_barrier_cost_study(str(source), str(tmp_path / "out"))



def test_study_does_not_inspect_corrupted_excluded_tail(tmp_path):
    source = tmp_path / "gram.csv"
    frame = _candles(6000)
    cutoff = 4200
    frame.loc[cutoff:, "open_time"] = frame.loc[cutoff - 1, "open_time"]
    frame.loc[cutoff:, ["open", "high", "low", "close"]] = 0.0
    frame.loc[cutoff:, "volume"] = -1.0
    frame.to_csv(source, index=False)

    result = run_triple_barrier_cost_study(
        str(source), str(tmp_path / "study"),
    )

    assert result["data"]["pre_holdout_rows_before_feature_engineering"] == cutoff
    assert result["safety"]["real_orders_enabled"] is False
