import numpy as np
import pandas as pd

from neurogram.training import _paper_metrics


def test_paper_metrics_respects_probability_threshold_and_costs():
    frame = pd.DataFrame({"close": [100.0, 101.0, 102.0, 103.0, 104.0]})
    result = _paper_metrics(frame, np.array([0, 1]), np.array([0.8, 0.5]),
                            0.6, 0.001, 0.001, 1)
    assert result["trades"] == 1
    assert result["net_return"] > 0
    assert result["win_rate"] == 1.0


def test_no_trade_when_probability_is_neutral():
    frame = pd.DataFrame({"close": [100.0, 101.0, 102.0]})
    result = _paper_metrics(frame, np.array([0]), np.array([0.5]),
                            0.6, 0.001, 0.001, 1)
    assert result["trades"] == 0
    assert result["net_return"] == 0.0


def test_paper_metrics_does_not_overlap_positions():
    frame = pd.DataFrame({"close": [100.0, 101.0, 102.0, 103.0, 104.0]})
    result = _paper_metrics(frame, np.array([0, 1, 2]), np.array([0.9, 0.9, 0.9]),
                            0.6, 0.0, 0.0, 2)
    assert result["trades"] == 2


def test_candle_validation_rejects_gaps():
    import pytest
    from neurogram.training import _validate_candles
    frame = pd.DataFrame({
        "open_time": pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T00:30:00Z"]),
        "open": [1.0, 1.0], "high": [1.1, 1.1], "low": [0.9, 0.9],
        "close": [1.0, 1.0], "volume": [10.0, 10.0],
    })
    with pytest.raises(ValueError, match="continuous"):
        _validate_candles(frame)


def test_candle_validation_rejects_invalid_ohlc():
    import pytest
    from neurogram.training import _validate_candles
    frame = pd.DataFrame({
        "open_time": pd.to_datetime(["2026-01-01T00:00:00Z"]),
        "open": [1.2], "high": [1.1], "low": [0.9],
        "close": [1.0], "volume": [10.0],
    })
    with pytest.raises(ValueError, match="inconsistent"):
        _validate_candles(frame)


def test_candle_validation_rejects_duplicate_timestamps():
    import pytest
    from neurogram.training import _validate_candles
    frame = pd.DataFrame({
        "open_time": pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"]),
        "open": [1.0, 1.0], "high": [1.1, 1.1], "low": [0.9, 0.9],
        "close": [1.0, 1.0], "volume": [10.0, 10.0],
    })
    with pytest.raises(ValueError, match="duplicate"):
        _validate_candles(frame)
