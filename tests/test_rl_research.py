import numpy as np
import pytest

pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env

from neurogram.rl_research import GramPaperTradingEnv


def test_ppo_environment_passes_gymnasium_checker():
    features = np.zeros((12, 3), dtype=np.float32)
    closes = np.linspace(100.0, 106.0, num=12)
    env = GramPaperTradingEnv(features, closes, episode_steps=5)
    check_env(env, skip_render_check=True)


def test_ppo_environment_is_paper_only_and_charges_turnover():
    features = np.zeros((8, 3), dtype=np.float32)
    closes = np.array([100, 101, 102, 103, 104, 105, 106, 107], dtype=float)
    env = GramPaperTradingEnv(
        features, closes, fee_rate_per_side=0.001,
        slippage_rate_per_side=0.001, episode_steps=3,
    )
    observation, info = env.reset(seed=7)
    assert observation.shape == (4,)
    assert info["paper_only"] is True

    _obs, reward, terminated, truncated, step_info = env.step(2)
    assert reward > 0
    assert terminated is False
    assert truncated is False
    assert step_info["turnover"] == 1
    assert step_info["real_orders_enabled"] is False

    _obs, _reward, terminated, _truncated, _info = env.step(2)
    assert terminated is False
    _obs, _reward, terminated, _truncated, final_info = env.step(2)
    assert terminated is True
    assert final_info["position"] == 0


def test_ppo_environment_rejects_bad_market_data():
    with pytest.raises(ValueError, match="positive"):
        GramPaperTradingEnv(np.zeros((4, 2)), np.array([1.0, 0.0, 1.0, 1.0]))


def test_ppo_research_cli_dispatches_to_isolated_trainer(monkeypatch, capsys):
    import sys

    from neurogram import cli, rl_research

    captured = {}

    def fake_train(**kwargs):
        captured.update(kwargs)
        return {"algorithm": "PPO", "paper_only": True, "real_orders_enabled": False}

    monkeypatch.setattr(cli, "load_config", lambda: {})
    monkeypatch.setattr(rl_research, "train_ppo_research", fake_train)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "neurogram", "ppo-research", "--data", "gram.csv",
            "--output", "ppo-run", "--timesteps", "12000", "--seed", "123",
        ],
    )

    cli.main()

    assert captured == {
        "data_path": "gram.csv",
        "output_dir": "ppo-run",
        "total_timesteps": 12000,
        "seed": 123,
    }
    assert '"algorithm": "PPO"' in capsys.readouterr().out


def test_ppo_evaluation_labels_bar_profit_factor_and_includes_round_trip_costs():
    from neurogram.rl_research import _evaluate

    class AlwaysLong:
        def predict(self, observation, deterministic=True):
            return 2, None

    features = np.zeros((6, 2), dtype=np.float32)
    closes = np.array([100, 101, 102, 101, 103, 104], dtype=float)
    metrics = _evaluate(AlwaysLong(), features, closes)

    assert metrics["profit_factor_definition"].startswith("sum of positive per-bar")
    assert metrics["position_changes_including_final_close"] == 2
    assert metrics["turnover_units_including_final_close"] == 2
    assert metrics["estimated_cost_fraction"] == pytest.approx(0.0014)
    assert metrics["benchmarks"]["always_flat_net_return"] == 0.0
    assert "buy_and_hold_net_return" in metrics["benchmarks"]


def test_ppo_research_rejects_non_contiguous_feature_rows():
    from neurogram.rl_research import _require_contiguous_rows

    _require_contiguous_rows(np.array([False, True, True, True]), "training")
    with pytest.raises(ValueError, match="contain gaps"):
        _require_contiguous_rows(
            np.array([False, True, True, False, True]), "validation"
        )
