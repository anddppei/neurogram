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
