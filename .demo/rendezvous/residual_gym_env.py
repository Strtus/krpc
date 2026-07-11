"""Residual-RL gym env: action is a correction on top of a PD baseline."""

from __future__ import annotations

from typing import Optional, SupportsFloat, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .env import RendezvousEnv
from .mock_dynamics import MockConfig
from .pd_controller import PDApproachController


class ResidualDockingGymEnv(gym.Env):
    """Observation unchanged; action in [-1,1]^3 scales a residual acceleration.

    Applied command: clip(pd_acc + residual_scale * action, -max_acc, max_acc)
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        max_steps: int = 800,
        max_acc: float = 0.8,
        residual_scale: float = 0.4,
        success_bonus: float = 150.0,
    ) -> None:
        super().__init__()
        self.max_acc = float(max_acc)
        self.residual_scale = float(residual_scale)
        self._env = RendezvousEnv(
            mock_config=MockConfig(max_acc=max_acc),
            max_steps=max_steps,
            success_bonus=success_bonus,
        )
        self._pd = PDApproachController(hold_distance=8.0)
        high = np.array([80.0, 80.0, 80.0, 5.0, 5.0, 5.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        obs, info = self._env.reset(seed=seed)
        clean = {"t": info.get("t", 0.0), "distance": float(info["state"].distance)}
        return obs.astype(np.float32), clean

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, SupportsFloat, bool, bool, dict]:
        state = self._env.sim.state()
        pd_acc = self._pd.acceleration(state)
        residual = np.clip(np.asarray(action, dtype=np.float64).reshape(3), -1.0, 1.0)
        acc = pd_acc + self.residual_scale * residual
        n = float(np.linalg.norm(acc))
        if n > self.max_acc and n > 0:
            acc = acc * (self.max_acc / n)
        result = self._env.step(acc)
        info = {
            "t": result.info.get("t", 0.0),
            "success": bool(result.info.get("success", False)),
            "crashed": bool(result.info.get("crashed", False)),
            "lost": bool(result.info.get("lost", False)),
            "distance": float(result.state.distance) if result.state else 0.0,
            "steps": result.info.get("steps", 0),
        }
        return (
            result.obs.astype(np.float32),
            float(result.reward),
            bool(result.terminated),
            bool(result.truncated),
            info,
        )
