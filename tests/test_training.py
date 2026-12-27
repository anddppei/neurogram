import numpy as np
import pandas as pd

from neurogram.training import _paper_metrics


def _passing_walk_forward():
    return {"folds": [
        {"fold": index, "gru": {"paper_fixed_threshold": {
            "trades": 40, "net_return": 0.02, "profit_factor": 1.1,
            "max_drawdown": 0.10,
        }}}
        for index in range(1, 4)
    ]}


def test_paper_metrics_respects_probability_threshold_and_costs():
    frame = pd.DataFrame({"open": [100.0, 100.5, 101.5, 102.5, 103.5], "close": [100.0, 101.0, 102.0, 103.0, 104.0]})
    result = _paper_metrics(frame, np.array([0, 1]), np.array([0.8, 0.5]),
                            0.6, 0.001, 0.001, 1)
    assert result["trades"] == 1
    assert result["net_return"] > 0
    assert result["win_rate"] == 1.0


def test_no_trade_when_probability_is_neutral():
    frame = pd.DataFrame({"open": [100.0, 100.5, 101.5], "close": [100.0, 101.0, 102.0]})
    result = _paper_metrics(frame, np.array([0]), np.array([0.5]),
                            0.6, 0.001, 0.001, 1)
    assert result["trades"] == 0
    assert result["net_return"] == 0.0


def test_paper_metrics_does_not_overlap_positions():
    frame = pd.DataFrame({"open": [100.0, 100.5, 101.5, 102.5, 103.5], "close": [100.0, 101.0, 102.0, 103.0, 104.0]})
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


def test_validation_threshold_selection_fails_closed_when_no_candidate_passes():
    from neurogram.training import _select_validation_threshold
    frame = pd.DataFrame({"open": np.linspace(100.0, 90.0, 500), "close": np.linspace(100.0, 90.0, 500)})
    indices = np.arange(0, 400, 1)
    probabilities = np.full(len(indices), 0.5)
    result = _select_validation_threshold(frame, indices, probabilities,
                                          0.0005, 0.0002, 4, minimum_trades=10)
    assert result["status"] == "blocked"
    assert result["selected_threshold"] is None
    assert result["reason"].startswith("No validation threshold")


def test_validation_threshold_selection_records_candidates_without_test_input():
    from neurogram.training import _select_validation_threshold
    frame = pd.DataFrame({"open": np.linspace(100.0, 130.0, 500), "close": np.linspace(100.0, 130.0, 500)})
    indices = np.arange(0, 400, 1)
    probabilities = np.full(len(indices), 0.9)
    result = _select_validation_threshold(frame, indices, probabilities,
                                          0.0, 0.0, 1, minimum_trades=10)
    assert len(result["candidates"]) == 8
    assert all(item["trades"] >= 0 for item in result["candidates"])
    assert result["status"] in {"blocked", "validation_passed"}


def test_walk_forward_robustness_requires_repeated_after_cost_success():
    from neurogram.training import _evaluate_walk_forward_robustness

    result = _evaluate_walk_forward_robustness(_passing_walk_forward())
    assert result["status"] == "passed"
    assert result["passing_folds"] == 3

    weak = _passing_walk_forward()
    weak["folds"][0]["gru"]["paper_fixed_threshold"]["net_return"] = -0.01
    weak["folds"][1]["gru"]["paper_fixed_threshold"]["profit_factor"] = 0.9
    result = _evaluate_walk_forward_robustness(weak)
    assert result["status"] == "passed"
    assert result["passing_folds"] == 1 + 0 + 1


def test_walk_forward_robustness_fails_closed_on_insufficient_or_weak_folds():
    from neurogram.training import _evaluate_walk_forward_robustness

    assert _evaluate_walk_forward_robustness({"folds": []})["status"] == "insufficient_folds"
    weak = _passing_walk_forward()
    for fold in weak["folds"]:
        fold["gru"]["paper_fixed_threshold"]["net_return"] = -0.01
    assert _evaluate_walk_forward_robustness(weak)["status"] == "blocked"


def test_independent_test_gate_blocks_candidate_when_holdout_fails():
    from neurogram.training import _evaluate_candidate_gate
    validation = {"selected_threshold": 0.63}
    test = {"trades": 59, "net_return": -0.0436, "profit_factor": 0.93,
            "max_drawdown": 0.1926}
    result = _evaluate_candidate_gate(validation, test, walk_forward=_passing_walk_forward())
    assert result["status"] == "blocked_independent_test"
    assert "do not tune" in result["reason"]


def test_independent_test_gate_requires_validation_minimum_trades_and_walk_forward():
    from neurogram.training import _evaluate_candidate_gate
    good_test = {"trades": 40, "net_return": 0.02, "profit_factor": 1.1,
                 "max_drawdown": 0.10}
    assert _evaluate_candidate_gate({"selected_threshold": None}, good_test)["status"] == "blocked_validation"
    assert _evaluate_candidate_gate(
        {"selected_threshold": 0.63}, {**good_test, "trades": 29},
        walk_forward=_passing_walk_forward()
    )["status"] == "blocked_independent_test"
    assert _evaluate_candidate_gate(
        {"selected_threshold": 0.63}, good_test,
        walk_forward=_passing_walk_forward()
    )["status"] == "eligible_for_paper_forward_review"
    weak = _passing_walk_forward()
    for fold in weak["folds"]:
        fold["gru"]["paper_fixed_threshold"]["net_return"] = -0.01
    assert _evaluate_candidate_gate(
        {"selected_threshold": 0.63}, good_test, walk_forward=weak
    )["status"] == "blocked_walk_forward_robustness"


def test_consumed_historical_holdout_cannot_authorize_candidate():
    from neurogram.training import _evaluate_candidate_gate
    result = _evaluate_candidate_gate(
        {"selected_threshold": 0.63},
        {"trades": 100, "net_return": 0.20, "profit_factor": 2.0,
         "max_drawdown": 0.05},
        holdout_consumed=True,
    )
    assert result["status"] == "blocked_consumed_holdout"
    assert "prospective paper-forward" in result["reason"]


def test_inference_indices_include_neutral_bars_and_keep_horizon_in_split():
    from neurogram.training import _inference_indices

    indices = _inference_indices(start=100, end=200, horizon=4, sequence_length=64)
    assert indices[0] == 100
    assert indices[-1] == 195
    assert len(indices) == 96
    assert np.array_equal(indices, np.arange(100, 196))


def test_inference_indices_respect_sequence_warmup():
    from neurogram.training import _inference_indices

    indices = _inference_indices(start=0, end=100, horizon=4, sequence_length=64)
    assert indices[0] == 63
    assert indices[-1] == 95


def test_class_weight_correction_recovers_unweighted_posterior():
    from neurogram.training import _correct_class_weighted_probabilities

    # q = w1*p / (w1*p + w0*(1-p)); inverse weighting recovers p.
    corrected = _correct_class_weighted_probabilities(
        np.array([0.8, 0.2]), np.array([2.0, 1.0])
    )
    assert np.allclose(corrected, [8 / 9, 1 / 3])


def test_class_weight_correction_handles_probability_boundaries():
    from neurogram.training import _correct_class_weighted_probabilities

    corrected = _correct_class_weighted_probabilities(
        np.array([0.0, 1.0]), np.array([1.5, 0.75])
    )
    assert np.array_equal(corrected, [0.0, 1.0])


def test_class_weight_correction_rejects_invalid_weights_and_probabilities():
    import pytest
    from neurogram.training import _correct_class_weighted_probabilities

    with pytest.raises(ValueError, match="class_weights"):
        _correct_class_weighted_probabilities(np.array([0.5]), np.array([1.0]))
    with pytest.raises(ValueError, match="probabilities"):
        _correct_class_weighted_probabilities(np.array([1.2]), np.array([1.0, 1.0]))


def test_walk_forward_folds_are_expanding_and_purged_inside_training_only():
    from neurogram.training import _build_walk_forward_folds

    targets = np.arange(63, 700)
    folds = _build_walk_forward_folds(
        targets, train_end=700, sequence_length=64, horizon=4,
        n_splits=3, min_train_fraction=0.4,
    )
    assert len(folds) == 3
    previous_train_size = 0
    for fold in folds:
        train = fold["train_targets"]
        validation = fold["validation_targets"]
        assert len(train) > previous_train_size
        assert train.max() < fold["validation_start"] - 4
        assert validation.min() >= fold["validation_start"]
        assert validation.max() < fold["validation_end"]
        assert fold["validation_end"] <= 700 - 4
        previous_train_size = len(train)


def test_walk_forward_fold_builder_rejects_invalid_configuration():
    import pytest
    from neurogram.training import _build_walk_forward_folds

    with pytest.raises(ValueError, match="n_splits"):
        _build_walk_forward_folds(np.arange(100), 200, 64, 4, n_splits=1)


def test_walk_forward_research_runs_fold_local_scalers_and_baseline():
    from neurogram.training import _run_walk_forward_research

    rng = np.random.default_rng(7)
    rows, feature_count = 420, 5
    x_raw = rng.normal(size=(rows, feature_count)).astype(np.float32)
    y = np.where(x_raw[:, 0] > 0, 1.0, 0.0)
    y[::7] = np.nan
    closes = 100 * np.cumprod(1 + rng.normal(0, 0.002, size=rows))
    opens = closes * (1 + rng.normal(0, 0.0005, size=rows))
    cfg = {"training": {
        "walk_forward_splits": 3, "walk_forward_min_train_fraction": 0.4,
        "seed": 11, "batch_size": 32, "epochs": 2, "patience": 1,
        "hidden_size": 8, "learning_rate": 0.001,
    }, "evaluation": {"probability_threshold": 0.60}}
    result = _run_walk_forward_research(
        x_raw, y, opens, closes, train_end=360, seq_len=12, horizon=2,
        cfg=cfg, fee=0.0005, slippage=0.0002,
        feature_names=["core_a", "core_b", "mtf_1H_return_1", "mtf_1H_rsi_6",
                       "mtf_4H_return_1"])
    assert result["status"] == "completed"
    assert result["fold_count"] == 3
    for fold in result["folds"]:
        assert fold["scaler_fit_end_exclusive"] == fold["validation_start"] - 2
        assert fold["train_target_end"] < fold["validation_start"] - 2
        assert "classification" in fold["gru"]
        assert "classification" in fold["logistic_baseline"]
        assert fold["gru"]["paper_fixed_threshold"]["trades"] >= 0
        assert fold["generalization_gap_at_best_epoch"] == (
            fold["validation_loss_at_best_epoch"] - fold["train_loss_at_best_epoch"]
        )
        assert fold["epoch_selection_method"] == (
            "purged_chronological_inner_validation_then_outer_train_refit"
        )
        assert fold["outer_validation_used_for_early_stopping"] is False
        assert fold["epoch_selection_validation_start"] < fold["validation_start"]
        assert fold["epoch_selection_train_targets"] > 0
        assert fold["epoch_selection_validation_targets"] > 0
        ablation = fold["multi_timeframe_ablation"]
        assert ablation["method"] == "fold_local_zero_at_training_mean_inference_ablation"
        assert set(ablation["groups"]) == {"1H", "4H"}
        assert ablation["groups"]["1H"]["feature_count"] == 2


def test_feature_variant_columns_are_pre_registered_and_exclude_news_from_base():
    from neurogram.training import _feature_variant_columns

    names = [
        "return_1", "math_realized_vol_16", "news_sentiment_4h",
        "technical_score", "fusion_score", "mtf_1m_return_1",
        "mtf_5m_rsi_6", "mtf_1H_return_1", "mtf_4H_rsi_6",
        "mtf_1D_return_1", "mtf_1W_return_1",
    ]
    variants = _feature_variant_columns(names)
    assert variants["base_15m"] == ["return_1", "math_realized_vol_16"]
    assert variants["fast_context"] == [
        "return_1", "math_realized_vol_16", "mtf_1m_return_1", "mtf_5m_rsi_6"
    ]
    assert variants["intraday_context"] == [
        "return_1", "math_realized_vol_16", "mtf_1H_return_1", "mtf_4H_rsi_6"
    ]
    assert variants["slow_context"] == [
        "return_1", "math_realized_vol_16", "mtf_1D_return_1", "mtf_1W_return_1"
    ]
    assert variants["full_context"] == names


def test_feature_variant_columns_skip_unavailable_context_groups():
    from neurogram.training import _feature_variant_columns

    variants = _feature_variant_columns(["return_1", "math_log_return_1"])
    assert set(variants) == {"base_15m", "full_context"}
    assert variants["base_15m"] == ["return_1", "math_log_return_1"]



def test_model_complexity_comparison_uses_only_base_features_and_fixed_folds():
    from neurogram.training import _run_model_complexity_comparison

    rng = np.random.default_rng(19)
    rows = 260
    features = pd.DataFrame({
        "return_1": rng.normal(size=rows),
        "math_volatility": rng.normal(size=rows),
        "mtf_1H_return_1": rng.normal(size=rows),
    })
    y = rng.integers(0, 2, size=rows).astype(float)
    y[::9] = np.nan
    closes = 100 * np.cumprod(1 + rng.normal(0, 0.002, size=rows))
    opens = closes * (1 + rng.normal(0, 0.0005, size=rows))
    cfg = {
        "training": {
            "hidden_size": 8, "model_dropout": 0.2, "weight_decay": 0.01,
            "logistic_c": 1.0, "walk_forward_splits": 2,
            "walk_forward_min_train_fraction": 0.4, "seed": 13,
            "batch_size": 32, "epochs": 2, "patience": 1,
            "learning_rate": 0.001,
        },
        "evaluation": {"probability_threshold": 0.60},
    }
    result = _run_model_complexity_comparison(
        features, y, opens, closes, train_end=210, seq_len=12, horizon=2,
        cfg=cfg, fee=0.0005, slippage=0.0002,
    )
    assert result["status"] == "completed"
    assert result["features"] == "base_15m_only"
    assert result["holdout_access"] is False
    assert result["threshold"] == 0.60
    assert set(result["variants"]) == {"reference_gru_64", "compact_gru_16"}
    for variant in result["variants"].values():
        assert variant["fold_count"] == 2
        assert variant["feature_names"] == ["return_1", "math_volatility"]
        assert all(fold["gru"]["paper_fixed_threshold"]["trades"] >= 0
                   for fold in variant["folds"])



def test_compact_candidate_export_uses_only_pre_holdout_base_features(tmp_path):
    import json
    from neurogram.training import _export_compact_candidate

    rows = 220
    rng = np.random.default_rng(23)
    features = pd.DataFrame({
        "return_1": rng.normal(0, 0.01, rows),
        "math_realized_vol_16": rng.uniform(0.001, 0.02, rows),
        "news_sentiment_4h": rng.normal(size=rows),
        "technical_score": rng.normal(size=rows),
        "mtf_1H_return_1": rng.normal(size=rows),
    })
    labels = np.where(np.arange(rows) % 2 == 0, 1.0, 0.0)
    labels[::9] = np.nan
    times = pd.date_range("2026-01-01", periods=rows, freq="15min", tz="UTC").astype(str).to_numpy()
    config = {
        "training": {
            "sequence_length": 8, "batch_size": 32, "learning_rate": 0.001,
            "seed": 17,
        },
        "evaluation": {"probability_threshold": 0.60},
    }
    comparison = {
        "variants": {
            "compact_gru_16": {
                "fold_count": 3,
                "folds": [{"best_epoch": 2}, {"best_epoch": 4}, {"best_epoch": 3}],
            }
        }
    }

    result = _export_compact_candidate(
        features, labels, times, val_end=180, seq_len=8, horizon=2,
        cfg=config, complexity_comparison=comparison,
        output_dir=tmp_path / "out",
    )
    candidate = json.loads((tmp_path / "out" / "compact_gru16_candidate.json").read_text())

    assert result["status"] == "exported_candidate_not_activated"
    assert len(result["artifact_sha256"]) == 64
    assert result["fixed_epochs"] == 3
    assert result["historical_holdout_used"] is False
    assert candidate["feature_names"] == ["return_1", "math_realized_vol_16"]
    assert candidate["training"]["input_data_end_index_exclusive"] == 180
    assert candidate["training"]["target_end_index"] < 178
    assert candidate["source_data_scope"] == "pre_holdout_feature_rows_and_eligible_labels_only"
    assert len(candidate["source_data_sha256"]) == 64
    assert candidate["activation_state"] == "candidate_export_only_parity_not_yet_verified"
    assert candidate["forecast_creation_enabled"] is False
    assert candidate["real_orders_enabled"] is False
    assert len(candidate["weights"]["weight_ih_l0"]) == 3 * 16 * 2


def test_compact_candidate_export_requires_multiple_walk_forward_folds(tmp_path):
    import pytest
    from neurogram.training import _export_compact_candidate

    with pytest.raises(RuntimeError, match="at least two"):
        _export_compact_candidate(
            pd.DataFrame({"return_1": np.ones(100)}),
            np.tile([0.0, 1.0], 50),
            np.arange(100).astype(str), val_end=80, seq_len=8, horizon=2,
            cfg={"training": {}, "evaluation": {}},
            complexity_comparison={"variants": {"compact_gru_16": {"fold_count": 1, "folds": []}}},
            output_dir=tmp_path,
        )



def test_paper_metrics_enters_at_next_candle_open_not_signal_close():
    frame = pd.DataFrame({
        "open": [100.0, 110.0, 111.0],
        "close": [100.0, 105.0, 112.0],
    })
    result = _paper_metrics(frame, np.array([0]), np.array([0.9]),
                            0.6, 0.0, 0.0, 1)
    assert result["trades"] == 1
    assert np.isclose(result["net_return"], 105.0 / 110.0 - 1.0)
    assert result["execution_model"] == "next_bar_open_to_horizon_close"
