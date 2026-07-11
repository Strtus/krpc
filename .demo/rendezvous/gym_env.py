"""Gymnasium wrapper around RendezvousEnv for Stable-Baselines3."""

from __future__ import annotations

from typing import Any, Optional, SupportsFloat, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .env import RendezvousEnv
from .mock_dynamics import MockConfig


class DockingGymEnv(gym.Env):
    """Continuous docking approach in the target docking-port frame.

    Observation: [x, y, z, vx, vy, vz]
    Action: acceleration [ax, ay, az] clipped to [-max_acc, max_acc]
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        max_steps: int = 800,
        max_acc: float = 0.8,
        success_bonus: float = 100.0,
        mock_config: MockConfig | None = None,
    ) -> None:
        super().__init__()
        cfg = mock_config or MockConfig(max_acc=max_acc)
        self._env = RendezvousEnv(
            mock_config=cfg,
            max_steps=max_steps,
            success_bonus=success_bonus,
        )
        self.max_acc = float(max_acc)
        high = np.array([80.0, 80.0, 80.0, 5.0, 5.0, 5.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)
        self.action_space = spaces.Box(
            low=-self.max_acc,
            high=self.max_acc,
            shape=(3,),
            dtype=np.float32,
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        obs, info = self._env.reset(seed=seed)
        # Drop non-serializable RelativeState for SB3 logging.
        clean = {
            "t": info.get("t", 0.0),
            "distance": float(info["state"].distance),
        }
        return obs.astype(np.float32), clean

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, SupportsFloat, bool, bool, dict]:
        action = np.asarray(action, dtype=np.float64).reshape(3)
        action = np.clip(action, -self.max_acc, self.max_acc)
        result = self._env.step(action)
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

    def render(self) -> None:
        return None
