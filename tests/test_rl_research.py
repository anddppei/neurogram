import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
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
