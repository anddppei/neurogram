import pandas as pd
import pytest
from neurogram.config import load_config
from neurogram.features import build_features
from neurogram.dataset import chronological_splits
from neurogram.evaluation import net_round_trip_return

def test_config_is_gram_only():
    cfg = load_config()
    assert cfg["market"]["symbol"] == "GRAMUSDT"
    assert cfg["evaluation"]["paper_only"] is True

def test_feature_builder_is_causal_shape():
    candles = pd.DataFrame({
        "open": [1.0+i for i in range(80)],
        "high": [1.2+i for i in range(80)],
        "low": [0.8+i for i in range(80)],
        "close": [1.1+i for i in range(80)],
        "volume": [100+i for i in range(80)]
    })
    features = build_features(candles)
    assert len(features) == len(candles)
    assert "ema_gap_21" in features

def test_chronological_split():
    frame = pd.DataFrame({"x": range(100)})
    train, validation, test = chronological_splits(frame)
    assert train.x.max() < validation.x.min()
    assert validation.x.max() < test.x.min()

def test_holdout_is_nonempty():
    with pytest.raises(ValueError):
        chronological_splits(pd.DataFrame({"x": range(10)}), .8, .2)

def test_costs_are_deducted():
    assert net_round_trip_return(1, .01, .001, .001) == pytest.approx(.006)


def test_labels_require_move_to_clear_round_trip_costs():
    from neurogram.dataset import make_labels
    candles = pd.DataFrame({"close": [100.0, 100.1, 100.2, 100.5, 100.6, 100.7]})
    labels = make_labels(
        candles, horizon=1, neutral_band=0.001,
        fee_rate_per_side=0.0005, slippage_rate_per_side=0.0002,
        min_net_edge=0.0005,
    )
    # Required gross move is 0.19%; smaller moves remain neutral.
    assert pd.isna(labels.iloc[0])
    assert pd.isna(labels.iloc[1])
    assert labels.iloc[2] == 1
    assert pd.isna(labels.iloc[-1])


def test_cost_aware_labels_support_short_moves():
    from neurogram.dataset import make_labels
    candles = pd.DataFrame({"close": [100.0, 99.7, 99.6]})
    labels = make_labels(candles, horizon=1, neutral_band=0.001,
                         fee_rate_per_side=0.0005,
                         slippage_rate_per_side=0.0002,
                         min_net_edge=0.0005)
    assert labels.iloc[0] == 0
    assert pd.isna(labels.iloc[-1])


def test_probability_quality_metrics_report_calibration_and_proper_scores():
    from neurogram.evaluation import classification_metrics

    metrics = classification_metrics(
        [0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9], calibration_bins=10
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["brier_score"] == pytest.approx(0.085)
    assert metrics["log_loss"] == pytest.approx(
        -(2 * __import__("math").log(0.9) + 2 * __import__("math").log(0.6)) / 4
    )
    assert metrics["expected_calibration_error"] == pytest.approx(0.25)
    assert metrics["calibration_bin_count"] == 10
    assert sum(item["count"] for item in metrics["calibration_bins"]) == 4


def test_probability_quality_metrics_do_not_conflate_accuracy_with_calibration():
    from neurogram.evaluation import classification_metrics

    metrics = classification_metrics(
        [0, 1, 0, 1], [0.9, 0.9, 0.1, 0.1], calibration_bins=5
    )
    assert metrics["accuracy"] == 0.5
    assert metrics["brier_score"] == pytest.approx(0.41)
    assert metrics["expected_calibration_error"] == pytest.approx(0.4)


@pytest.mark.parametrize(
    "labels,probabilities,bins",
    [
        ([0, 1], [0.2], 10),
        ([[0], [1]], [0.2, 0.8], 10),
        ([0, 2], [0.2, 0.8], 10),
        ([0, 1], [0.2, float("nan")], 10),
        ([0, 1], [-0.1, 0.8], 10),
        ([0, 1], [0.2, 1.1], 10),
        ([0, 1], [0.2, 0.8], 0),
        ([0, 1], [0.2, 0.8], True),
        ([], [], 10),
    ],
)
def test_probability_quality_metrics_reject_invalid_inputs(labels, probabilities, bins):
    from neurogram.evaluation import classification_metrics

    with pytest.raises(ValueError):
        classification_metrics(labels, probabilities, calibration_bins=bins)
