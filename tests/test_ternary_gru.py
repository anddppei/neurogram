import numpy as np
import pandas as pd
import pytest
import torch

from neurogram.model import GRAMGRU, TernaryGRAMGRU
from neurogram.ternary_gru import (
    CLASS_LABELS,
    _class_weights,
    _classification_report,
    _correct_weighted_probabilities,
    _decision_probabilities,
    _fixed_horizon_targets,
    _outer_folds,
    _trade_metrics,
)


def test_ternary_gru_has_three_ordered_logits_and_binary_model_stays_compatible():
    x = torch.zeros((4, 64, 17), dtype=torch.float32)
    ternary = TernaryGRAMGRU(input_size=17, hidden_size=16, dropout=0.35)
    binary = GRAMGRU(input_size=17, hidden_size=16, dropout=0.35)
    assert ternary(x).shape == (4, 3)
    assert binary(x).shape == (4, 2)


def test_ternary_gru_rejects_invalid_architecture():
    with pytest.raises(ValueError, match="positive"):
        TernaryGRAMGRU(input_size=0)


def test_three_class_weight_correction_normalizes_each_row():
    probabilities = np.array([[0.2, 0.3, 0.5], [0.6, 0.2, 0.2]])
    weights = np.array([1.5, 0.75, 0.75])
    corrected = _correct_weighted_probabilities(probabilities, weights)
    assert corrected.shape == probabilities.shape
    assert np.all(corrected >= 0)
    assert np.allclose(corrected.sum(axis=1), 1.0)
    assert np.allclose(corrected[0], [0.2 / 1.5, 0.3 / 0.75, 0.5 / 0.75]
                       / np.sum([0.2 / 1.5, 0.3 / 0.75, 0.5 / 0.75]))


def test_frozen_abstention_policy_requires_direction_to_dominate_neutral_and_opposite():
    probabilities = np.array([
        [0.10, 0.20, 0.70],  # long
        [0.70, 0.20, 0.10],  # short
        [0.10, 0.65, 0.25],  # neutral dominates
        [0.40, 0.10, 0.50],  # below threshold
        [0.45, 0.10, 0.45],  # tie: abstain
    ])
    assert _decision_probabilities(probabilities, 0.60).tolist() == [1, -1, 0, 0, 0]


def test_fixed_horizon_labels_use_next_open_four_bar_exit_and_neutral_hurdle():
    frame = pd.DataFrame({
        "open": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        "close": [100.0, 100.0, 100.0, 100.0, 102.0, 98.0],
    })
    labels = _fixed_horizon_targets(frame, neutral_hurdle=0.01)
    assert labels.loc[0, "label"] == 1
    assert labels.loc[0, "gross_return"] == pytest.approx(0.02)
    assert np.isnan(labels.loc[2, "label"])


def test_outer_folds_are_chronological_and_purge_four_bar_labels():
    eligible = np.arange(63, 1000)
    folds = _outer_folds(eligible, train_end=1000)
    assert len(folds) == 3
    for fold in folds:
        assert fold["train_targets"].max() < fold["start"] - 4
        assert fold["validation_targets"].min() >= fold["start"]
        assert fold["validation_targets"].max() < fold["end"] - 4


def test_classification_report_uses_down_neutral_up_order():
    y_true = np.array([-1, 0, 1])
    probabilities = np.eye(3)
    result = _classification_report(y_true, probabilities)
    assert result["accuracy"] == 1.0
    assert result["brier_score"] == 0.0
    assert result["log_loss"] < 1e-8
    assert result["confusion_matrix_down_neutral_up"] == np.eye(3, dtype=int).tolist()
    assert tuple(CLASS_LABELS) == (-1, 0, 1)


def test_trade_metrics_skip_abstentions_and_ambiguous_rewards_and_stress_costs():
    indices = np.array([10, 11, 15, 20])
    decisions = np.array([1, 1, -1, 0])
    rewards = np.full(40, np.nan)
    rewards[10] = 0.01
    rewards[11] = 0.02
    rewards[15] = -0.01
    base = _trade_metrics(indices, decisions, rewards, cost=0.001)
    stressed = _trade_metrics(indices, decisions, rewards, cost=0.002)
    assert base["trades"] == 2  # 11 overlaps 10; 15 is next eligible, but its reward is valid
    assert base["net_return"] > stressed["net_return"]


def test_class_weights_are_fold_local_inverse_frequencies():
    weights = _class_weights(np.array([0] * 60 + [1] * 30 + [2] * 10))
    assert np.isclose(weights.mean(), 1.0)
    assert weights[2] > weights[1] > weights[0]
