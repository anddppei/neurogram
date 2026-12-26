import numpy as np
import pandas as pd
import pytest

from neurogram.open_interest_volatility import (
    _future_realized_volatility,
    _har_volatility_features,
    _oi_features,
    run_open_interest_volatility_study,
)


def _aligned(rows=3600):
    rng = np.random.default_rng(20261226)
    returns = rng.normal(0, 0.0015, rows)
    close = 1.4 * np.exp(np.cumsum(returns))
    oi = 5_500_000 * np.exp(np.cumsum(rng.normal(0, 0.001, rows)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    return pd.DataFrame({
        "open_time": pd.date_range("2026-01-01", periods=rows, freq="15min", tz="UTC"),
        "open": open_, "high": high, "low": low, "close": close,
        "volume": rng.lognormal(5, 0.4, rows),
        "open_interest_contracts": oi,
        "open_interest_base": oi,
        "open_interest_usd": oi * close,
    })


def test_oi_features_are_past_only():
    frame = _aligned(240)
    first = _oi_features(frame)
    changed = frame.copy()
    changed.loc[200:, "open_interest_contracts"] *= 1.4
    changed.loc[200:, "open_interest_base"] *= 1.4
    changed.loc[200:, "open_interest_usd"] *= 1.4
    second = _oi_features(changed)
    pd.testing.assert_frame_equal(
        first.iloc[:200].reset_index(drop=True),
        second.iloc[:200].reset_index(drop=True),
    )


def test_har_volatility_features_are_past_only():
    frame = _aligned(240)
    first = _har_volatility_features(frame["close"])
    changed = frame.copy()
    changed.loc[200:, "close"] *= 1.3
    second = _har_volatility_features(changed["close"])
    pd.testing.assert_frame_equal(
        first.iloc[:200].reset_index(drop=True),
        second.iloc[:200].reset_index(drop=True),
    )


def test_future_volatility_target_is_shifted_forward():
    close = pd.Series([100.0, 101.0, 99.0, 102.0, 100.0, 105.0, 104.0])
    target = _future_realized_volatility(close)
    assert target.iloc[0] > 0
    assert target.iloc[1] > 0
    assert target.iloc[-4:].isna().all()


def test_oi_volatility_study_excludes_retired_tail_and_is_research_only(tmp_path):
    source = tmp_path / "aligned.csv"
    _aligned().to_csv(source, index=False)
    report = run_open_interest_volatility_study(
        str(source), str(tmp_path / "study")
    )
    assert report["symbol"] == "GRAMUSDT"
    assert report["data"]["pre_holdout_rows"] == 2520
    assert report["data"]["excluded_retired_holdout_rows"] == 1080
    assert report["protocol"]["retired_holdout_access"] is False
    assert report["protocol"]["directional_prediction"] is False
    assert report["summary"]["fold_count"] == 3
    assert "supports_incremental_oi_value_without_usd" in report["summary"]
    assert "supports_incremental_oi_value_with_usd" in report["summary"]
    assert "price_plus_har" in report["folds"][0]
    assert "price_har_plus_oi_without_usd" in report["folds"][0]
    assert "price_har_plus_oi_with_usd" in report["folds"][0]
    assert report["protocol"]["har_windows_bars"] == [4, 16, 96]
    assert report["safety"]["real_orders_enabled"] is False
    assert report["safety"]["forecast_creation_enabled"] is False
    assert report["safety"]["champion_activated"] is False
    assert (tmp_path / "study" / "open_interest_volatility_study.json").is_file()
    repeated = run_open_interest_volatility_study(
        str(source), str(tmp_path / "study")
    )
    assert repeated["data"]["pre_holdout_sha256"] == report["data"]["pre_holdout_sha256"]


def test_study_rejects_non_contiguous_timestamps(tmp_path):
    frame = _aligned().drop(index=100).reset_index(drop=True)
    source = tmp_path / "bad.csv"
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="contiguous"):
        run_open_interest_volatility_study(str(source), str(tmp_path / "bad-study"))
