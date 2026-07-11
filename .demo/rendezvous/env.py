"""Gym-like rendezvous environment shared by mock and (later) kRPC backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .mock_dynamics import MockConfig, MockDockingSim
from .pd_controller import PDApproachController
from .relative_nav import RelativeState, reward_rendezvous


@dataclass
class StepResult:
    obs: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: Dict[str, Any] = field(default_factory=dict)
    state: Optional[RelativeState] = None


class RendezvousEnv:
    """Observation: [x,y,z,vx,vy,vz] in target docking frame.

    Action: desired acceleration [ax,ay,az] in the same frame, clipped by sim.
    """

    observation_size = 6
    action_size = 3

    def __init__(
        self,
        mock_config: MockConfig | None = None,
        max_steps: int = 2000,
        success_bonus: float = 100.0,
    ) -> None:
        self.sim = MockDockingSim(mock_config)
        self.max_steps = max_steps
        self.success_bonus = success_bonus
        self._steps = 0
        self._prev_distance: Optional[float] = None
        self.np_random = np.random.default_rng()

    def reset(self, seed: int | None = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        state = self.sim.reset(seed=seed)
        self._steps = 0
        self._prev_distance = state.distance
        return state.obs_vector, {"state": state, "t": self.sim.t}

    def step(self, action: np.ndarray) -> StepResult:
        state = self.sim.step(action)
        self._steps += 1
        reward, terminated, success = reward_rendezvous(
            state, prev_distance=self._prev_distance
        )
        if success:
            reward = self.success_bonus
        if self.sim.crashed:
            reward -= 100.0
            terminated = True
        if getattr(self.sim, "lost", False):
            # Large enough that "suicide to lose_distance" cannot be optimal.
            reward -= 250.0
            terminated = True
        truncated = self._steps >= self.max_steps
        if truncated and not terminated:
            # Timeout while still away from the port.
            reward -= 50.0
        info = {
            "state": state,
            "t": self.sim.t,
            "success": success,
            "crashed": self.sim.crashed,
            "lost": getattr(self.sim, "lost", False),
            "steps": self._steps,
        }
        self._prev_distance = state.distance
        return StepResult(
            obs=state.obs_vector,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
            state=state,
        )


def run_pd_episode(
    env: RendezvousEnv,
    controller: PDApproachController | None = None,
    seed: int | None = 0,
    render_every: int = 20,
) -> Dict[str, Any]:
    controller = controller or PDApproachController()
    obs, info = env.reset(seed=seed)
    state: RelativeState = info["state"]
    hist = []
    total_reward = 0.0

    while True:
        acc = controller.acceleration(state)
        result = env.step(acc)
        state = result.state  # type: ignore[assignment]
        total_reward += result.reward
        hist.append(
            {
                "t": result.info["t"],
                "distance": state.distance,
                "axial": state.axial_distance,
                "radial": state.radial_distance,
                "speed": state.speed,
                "reward": result.reward,
            }
        )
        if render_every and len(hist) % render_every == 0:
            print(
                f"t={result.info['t']:6.1f}s  d={state.distance:6.2f}m  "
                f"ax={state.axial_distance:+6.2f}  rad={state.radial_distance:5.2f}  "
                f"v={state.speed:5.2f}  R={total_reward:7.1f}"
            )
        if result.terminated or result.truncated:
            return {
                "success": bool(result.info.get("success")),
                "crashed": bool(result.info.get("crashed")),
                "steps": result.info["steps"],
                "t": result.info["t"],
                "total_reward": total_reward,
                "final_distance": state.distance,
                "history": hist,
            }
