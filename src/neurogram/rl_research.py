"""Optional PPO research environment for GRAMUSDT; never connects to an exchange."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .features import build_features

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # RL dependencies are an explicit optional extra.
    gym = None
    spaces = None


if gym is not None:
    _EnvBase = gym.Env
else:
    _EnvBase = object


class GramPaperTradingEnv(_EnvBase):
    """One-bar, 1x-exposure long/flat/short simulator with explicit turnover costs."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        features: np.ndarray,
        closes: np.ndarray,
        fee_rate_per_side: float = 0.0005,
        slippage_rate_per_side: float = 0.0002,
        random_start: bool = False,
        episode_steps: int | None = None,
    ):
        if gym is None:
            raise ImportError("Install NEUROGRAM RL extras: pip install -e '.[rl]'")
        self.features = np.asarray(features, dtype=np.float32)
        self.closes = np.asarray(closes, dtype=np.float64)
        if self.features.ndim != 2 or len(self.features) < 3:
            raise ValueError("features must be a 2D array with at least three rows")
        if len(self.closes) != len(self.features):
            raise ValueError("features and closes must have equal lengths")
        if not np.isfinite(self.features).all():
            raise ValueError("features must be finite")
        if not np.isfinite(self.closes).all() or (self.closes <= 0).any():
            raise ValueError("closes must be finite and positive")
        if not 0 <= fee_rate_per_side < 0.1 or not 0 <= slippage_rate_per_side < 0.1:
            raise ValueError("fee and slippage rates must be in [0, 0.1)")
        self.cost_per_side = float(fee_rate_per_side + slippage_rate_per_side)
        self.random_start = bool(random_start)
        self.episode_steps = int(episode_steps or (len(self.closes) - 1))
        if self.episode_steps < 2 or self.episode_steps > len(self.closes) - 1:
            raise ValueError("episode_steps must be between 2 and len(data)-1")
        self.action_space = spaces.Discrete(3)  # 0=short, 1=flat, 2=long
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.features.shape[1] + 1,), dtype=np.float32
        )
        self._start = 0
        self._index = 0
        self._end = 0
        self._position = 0
        self._equity = 1.0
        self._returns: list[float] = []

    def _observation(self) -> np.ndarray:
        return np.concatenate(
            [self.features[self._index], np.asarray([self._position], dtype=np.float32)]
        ).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        max_start = len(self.closes) - self.episode_steps - 1
        self._start = (
            int(self.np_random.integers(0, max_start + 1))
            if self.random_start and max_start > 0 else 0
        )
        self._index = self._start
        self._end = self._start + self.episode_steps
        self._position = 0
        self._equity = 1.0
        self._returns = []
        return self._observation(), {"paper_only": True, "start_index": self._start}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("action must be 0 (short), 1 (flat), or 2 (long)")
        target = int(action) - 1
        price_return = self.closes[self._index + 1] / self.closes[self._index] - 1.0
        turnover = abs(target - self._position)
        net_return = target * price_return - turnover * self.cost_per_side
        self._index += 1
        terminated = self._index >= self._end
        if terminated and target:
            net_return -= abs(target) * self.cost_per_side  # force-close at episode end
        net_return = max(float(net_return), -0.999999)
        self._equity *= 1.0 + net_return
        self._returns.append(net_return)
        self._position = 0 if terminated else target
        reward = float(np.log1p(net_return))
        info = {
            "net_return": net_return,
            "equity": self._equity,
            "turnover": turnover,
            "position": self._position,
            "paper_only": True,
            "real_orders_enabled": False,
        }
        return self._observation(), reward, terminated, False, info


def _evaluate(model, features: np.ndarray, closes: np.ndarray) -> dict:
    env = GramPaperTradingEnv(features, closes)
    observation, _ = env.reset(seed=0)
    returns = []
    actions = []
    terminated = False
    while not terminated:
        action, _ = model.predict(observation, deterministic=True)
        observation, _reward, terminated, _truncated, info = env.step(int(action))
        returns.append(info["net_return"])
        actions.append(int(action) - 1)
    values = np.asarray(returns, dtype=float)
    equity = np.cumprod(1.0 + values)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    gains = values[values > 0].sum()
    losses = -values[values < 0].sum()
    return {
        "bars": int(len(values)),
        "position_changes": int(np.count_nonzero(np.diff(np.asarray(actions), prepend=0))),
        "net_return": float(equity[-1] - 1.0),
        "profit_factor": float(gains / losses) if losses > 0 else (999.0 if gains > 0 else 0.0),
        "max_drawdown": float(np.max(1.0 - equity / peaks)),
        "long_fraction": float(np.mean(np.asarray(actions) == 1)),
        "short_fraction": float(np.mean(np.asarray(actions) == -1)),
        "flat_fraction": float(np.mean(np.asarray(actions) == 0)),
    }


def train_ppo_research(
    data_path: str,
    output_dir: str = "artifacts/ppo-research",
    total_timesteps: int = 50_000,
    seed: int = 42,
) -> dict:
    """Train PPO on the first 70% and evaluate on the next 15%; never read retired holdout."""
    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        raise ImportError("Install NEUROGRAM RL extras: pip install -e '.[rl]'") from exc
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2_147_483_647:
        raise ValueError("seed must be an integer between 0 and 2147483647")
    if not 1_000 <= total_timesteps <= 2_000_000:
        raise ValueError("total_timesteps must be between 1000 and 2000000")

    raw = pd.read_csv(data_path, parse_dates=["open_time"])
    if len(raw) < 2_000:
        raise ValueError("PPO research requires at least 2,000 chronological GRAMUSDT candles")
    if not raw["open_time"].is_monotonic_increasing or raw["open_time"].duplicated().any():
        raise ValueError("input candles must be strictly chronological without duplicates")
    # Retired final 15% is excluded before feature engineering and is never inspected.
    research_end = int(len(raw) * 0.85)
    raw = raw.iloc[:research_end].reset_index(drop=True)
    split = int(len(raw) * (0.70 / 0.85))
    if split < 1_000 or len(raw) - split < 200:
        raise ValueError("insufficient train/validation rows after the retired holdout boundary")
    features = build_features(raw).replace([np.inf, -np.inf], np.nan)
    valid = features.notna().all(axis=1).to_numpy(copy=True)
    valid &= np.isfinite(raw["close"].to_numpy(dtype=float))
    # Keep chronological positions; no rows from the retired holdout enter this matrix.
    x = features.to_numpy(dtype=np.float64)
    close = raw["close"].to_numpy(dtype=np.float64)
    train_mask = valid & (np.arange(len(raw)) < split)
    validation_mask = valid & (np.arange(len(raw)) >= split)
    if train_mask.sum() < 500 or validation_mask.sum() < 100:
        raise ValueError("insufficient feature-ready train or validation rows")
    scaler = StandardScaler().fit(x[train_mask])
    x_scaled = scaler.transform(x).astype(np.float32)
    train_x, train_close = x_scaled[train_mask], close[train_mask]
    validation_x, validation_close = x_scaled[validation_mask], close[validation_mask]
    if len(train_x) < 513:
        raise ValueError("not enough training rows for 512-step PPO episodes")

    import random
    random.seed(seed)
    np.random.seed(seed)
    train_env = GramPaperTradingEnv(
        train_x, train_close, random_start=True, episode_steps=512
    )
    model = PPO(
        "MlpPolicy", train_env, seed=seed, verbose=0,
        n_steps=512, batch_size=64, learning_rate=3e-4,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        ent_coef=0.01, device="cpu",
    )
    model.learn(total_timesteps=total_timesteps)
    validation = _evaluate(model, validation_x, validation_close)

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    model.save(str(root / "ppo_gramusdt_paper"))
    report = {
        "symbol": "GRAMUSDT",
        "interval": "15m",
        "algorithm": "PPO",
        "seed": seed,
        "total_timesteps": total_timesteps,
        "feature_names": list(features.columns),
        "train_rows": int(len(train_x)),
        "validation_rows": int(len(validation_x)),
        "retired_holdout_access": False,
        "split_policy": "chronological 70% train / next 15% validation / final 15% excluded before feature engineering",
        "validation_metrics": validation,
        "fee_rate_per_side": 0.0005,
        "slippage_rate_per_side": 0.0002,
        "exposure": "maximum 1x; long/flat/short; no leverage",
        "paper_only": True,
        "real_orders_enabled": False,
        "champion_activated": False,
        "model_file": "ppo_gramusdt_paper.zip",
    }
    (root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
