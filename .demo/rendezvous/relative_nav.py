"""Relative navigation math in a docking-port reference frame.

Docking-port frame convention (kRPC):
  - origin at the port
  - +Y along the port facing direction (docking axis)
  - +X right, +Z "down" of the port
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


Array3 = Tuple[float, float, float]


@dataclass(frozen=True)
class RelativeState:
    """Chaser docking-port state expressed in the target docking-port frame."""

    position: np.ndarray  # shape (3,)
    velocity: np.ndarray  # shape (3,)
    distance: float
    speed: float
    axial_distance: float  # along +Y (port facing)
    axial_speed: float
    radial_distance: float  # in XZ plane
    radial_speed: float
    docked: bool = False
    docking: bool = False

    @property
    def obs_vector(self) -> np.ndarray:
        """Flat observation useful for RL: [x,y,z,vx,vy,vz]."""
        return np.concatenate([self.position, self.velocity]).astype(np.float64)


def as_vec3(value: Array3 | np.ndarray) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).reshape(3)


def compute_relative_state(
    position: Array3 | np.ndarray,
    velocity: Array3 | np.ndarray,
    *,
    docked: bool = False,
    docking: bool = False,
) -> RelativeState:
    pos = as_vec3(position)
    vel = as_vec3(velocity)
    distance = float(np.linalg.norm(pos))
    speed = float(np.linalg.norm(vel))

    axial_distance = float(pos[1])
    axial_speed = float(vel[1])
    # Approach from in front of the port (+Y). Closing toward the port means
    # moving in -Y, so flip the sign when still in front for intuitive HUD.
    if axial_distance > 0:
        axial_speed_display = -axial_speed
    else:
        axial_speed_display = axial_speed

    radial = pos.copy()
    radial[1] = 0.0
    radial_distance = float(np.linalg.norm(radial))
    radial_vel = vel.copy()
    radial_vel[1] = 0.0
    radial_speed = float(np.linalg.norm(radial_vel))
    if radial_distance > 1e-9 and np.dot(radial_vel, radial) > 0:
        radial_speed *= -1.0

    return RelativeState(
        position=pos,
        velocity=vel,
        distance=distance,
        speed=speed,
        axial_distance=axial_distance,
        axial_speed=axial_speed_display,
        radial_distance=radial_distance,
        radial_speed=radial_speed,
        docked=docked,
        docking=docking,
    )


def approach_waypoint(
    state: RelativeState,
    *,
    hold_distance: float = 5.0,
    align_radial_tol: float = 0.5,
) -> np.ndarray:
    """Two-phase desired position in the target docking frame.

    1) While radially misaligned, hold on the docking axis at ``hold_distance``.
    2) Once aligned, command a point slightly closer than current axial range
       so the chaser creeps in; final capture aims at the origin.
    """
    if state.radial_distance > align_radial_tol:
        return np.array([0.0, hold_distance, 0.0], dtype=np.float64)

    # Final capture corridor.
    if state.radial_distance < 0.2 and state.axial_distance < 1.5:
        return np.array([0.0, 0.0, 0.0], dtype=np.float64)

    # Creep along +Y toward the port: always ask for ~1 m closer than now,
    # but never command behind the port.
    y = max(0.0, state.axial_distance - 1.0)
    y = min(y, hold_distance)
    return np.array([0.0, y, 0.0], dtype=np.float64)


def reward_rendezvous(
    state: RelativeState,
    *,
    prev_distance: Optional[float] = None,
    crash_speed: float = 2.0,
) -> Tuple[float, bool, bool]:
    """Return (reward, terminated, success)."""
    if state.docked:
        return 100.0, True, True
    if state.docking:
        return 5.0, False, False

    # Potential-based shaping around distance-to-go.
    r = 0.0
    if prev_distance is not None:
        r += 2.0 * (prev_distance - state.distance)

    # Keep the chaser in the approach corridor (in front of the port).
    r -= 0.05 * state.radial_distance
    r -= 0.02 * abs(state.speed)
    if state.axial_distance < 0.0:
        r -= 0.5 * abs(state.axial_distance)
    else:
        # Bonus for staying near the docking axis while approaching.
        r += 0.05 / (1.0 + state.radial_distance)

    r -= 0.005  # tiny step cost

    # Soft penalty for coming in too hot near contact.
    if state.distance < 2.0 and state.speed > crash_speed:
        r -= 10.0 * (state.speed - crash_speed)
        return r, True, False

    return r, False, False
