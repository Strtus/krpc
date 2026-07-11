"""PD translational controller in the target docking-port frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .relative_nav import RelativeState, approach_waypoint, as_vec3


@dataclass
class PDGains:
    kp: float = 0.15
    kd: float = 0.45
    max_acc: float = 0.6


@dataclass
class PhaseGains:
    """Slightly softer near contact."""

    far: PDGains
    near: PDGains
    near_distance: float = 8.0

    @classmethod
    def default(cls) -> "PhaseGains":
        return cls(
            far=PDGains(kp=0.12, kd=0.40, max_acc=0.8),
            near=PDGains(kp=0.08, kd=0.55, max_acc=0.25),
            near_distance=8.0,
        )


class PDApproachController:
    """Compute desired acceleration [ax, ay, az] in the target docking frame."""

    def __init__(
        self,
        gains: PhaseGains | None = None,
        hold_distance: float = 8.0,
        align_radial_tol: float = 0.6,
    ) -> None:
        self.gains = gains or PhaseGains.default()
        self.hold_distance = hold_distance
        self.align_radial_tol = align_radial_tol

    def desired_position(self, state: RelativeState) -> np.ndarray:
        return approach_waypoint(
            state,
            hold_distance=self.hold_distance,
            align_radial_tol=self.align_radial_tol,
        )

    def acceleration(self, state: RelativeState) -> np.ndarray:
        g = self.gains.near if state.distance < self.gains.near_distance else self.gains.far
        p_des = self.desired_position(state)
        v_des = np.zeros(3, dtype=np.float64)
        # Closing-speed profile along axis when aligned.
        if state.radial_distance < self.align_radial_tol:
            # Aim for ~0.15 m/s closing when far, slower when close.
            close_speed = float(np.clip(0.05 + 0.02 * state.axial_distance, 0.05, 0.35))
            v_des[1] = -close_speed if state.axial_distance > 0.2 else 0.0

        acc = g.kp * (p_des - state.position) + g.kd * (v_des - state.velocity)
        n = float(np.linalg.norm(acc))
        if n > g.max_acc and n > 0:
            acc = acc * (g.max_acc / n)
        return acc

    def control_inputs_from_acceleration(
        self,
        acc_target_frame: np.ndarray,
        *,
        vessel_forward: np.ndarray,
        vessel_right: np.ndarray,
        vessel_up: np.ndarray,
        accel_scale: float = 1.0,
    ) -> tuple[float, float, float]:
        """Project target-frame acceleration onto vessel pilot axes.

        Returns (forward, right, up) in [-1, 1].
        """
        acc = as_vec3(acc_target_frame)
        f = as_vec3(vessel_forward)
        r = as_vec3(vessel_right)
        u = as_vec3(vessel_up)
        # Normalize basis (KSP direction vectors are usually unit, but be safe).
        f = f / (np.linalg.norm(f) + 1e-12)
        r = r / (np.linalg.norm(r) + 1e-12)
        u = u / (np.linalg.norm(u) + 1e-12)

        forward = float(np.dot(acc, f) / max(accel_scale, 1e-6))
        right = float(np.dot(acc, r) / max(accel_scale, 1e-6))
        up = float(np.dot(acc, u) / max(accel_scale, 1e-6))
        return (
            float(np.clip(forward, -1.0, 1.0)),
            float(np.clip(right, -1.0, 1.0)),
            float(np.clip(up, -1.0, 1.0)),
        )
