"""Simple docking-frame double-integrator dynamics for offline demos / RL."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .relative_nav import RelativeState, compute_relative_state


@dataclass
class MockConfig:
    dt: float = 0.1
    max_acc: float = 0.8
    capture_distance: float = 0.35
    capture_speed: float = 0.25
    crash_speed_at_contact: float = 1.5
    # Mild target-frame "drag" so free drift settles a bit.
    damping: float = 0.01
    # Abort if the chaser drifts too far (keeps RL rewards bounded).
    lose_distance: float = 80.0


class MockDockingSim:
    """Point-mass chaser relative to a fixed target docking port."""

    def __init__(self, config: MockConfig | None = None) -> None:
        self.config = config or MockConfig()
        self.position = np.zeros(3, dtype=np.float64)
        self.velocity = np.zeros(3, dtype=np.float64)
        self.docked = False
        self.crashed = False
        self.lost = False
        self.t = 0.0

    def reset(
        self,
        position: np.ndarray | None = None,
        velocity: np.ndarray | None = None,
        seed: int | None = None,
    ) -> RelativeState:
        rng = np.random.default_rng(seed)
        if position is None:
            # Start in front of the port, with some radial offset.
            position = np.array(
                [
                    rng.uniform(-4.0, 4.0),
                    rng.uniform(12.0, 30.0),
                    rng.uniform(-4.0, 4.0),
                ],
                dtype=np.float64,
            )
        if velocity is None:
            velocity = rng.uniform(-0.3, 0.3, size=3).astype(np.float64)
            velocity[1] = rng.uniform(-0.2, 0.05)

        self.position = np.asarray(position, dtype=np.float64).reshape(3)
        self.velocity = np.asarray(velocity, dtype=np.float64).reshape(3)
        self.docked = False
        self.crashed = False
        self.lost = False
        self.t = 0.0
        return self.state()

    def state(self) -> RelativeState:
        return compute_relative_state(
            self.position,
            self.velocity,
            docked=self.docked,
            docking=False,
        )

    def step(self, acceleration: np.ndarray) -> RelativeState:
        if self.docked or self.crashed or self.lost:
            return self.state()

        cfg = self.config
        acc = np.asarray(acceleration, dtype=np.float64).reshape(3)
        n = float(np.linalg.norm(acc))
        if n > cfg.max_acc and n > 0:
            acc = acc * (cfg.max_acc / n)

        self.velocity = self.velocity + acc * cfg.dt
        self.velocity *= 1.0 - cfg.damping
        self.position = self.position + self.velocity * cfg.dt
        self.t += cfg.dt

        dist = float(np.linalg.norm(self.position))
        speed = float(np.linalg.norm(self.velocity))
        if dist > cfg.lose_distance:
            self.lost = True
        elif dist <= cfg.capture_distance:
            if speed <= cfg.capture_speed and self.position[1] >= -0.2:
                self.docked = True
                self.position[:] = 0.0
                self.velocity[:] = 0.0
            elif speed > cfg.crash_speed_at_contact:
                self.crashed = True

        return self.state()
