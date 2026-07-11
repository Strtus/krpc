"""Terminal HUD for relative docking navigation."""

from __future__ import annotations

import os
import time
from typing import Optional

from .relative_nav import RelativeState


def _clear() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def format_hud(
    state: RelativeState,
    *,
    title: str = "Docking Relative Nav",
    extra_lines: Optional[list[str]] = None,
    desired_y: Optional[float] = None,
    action: Optional[tuple[float, float, float]] = None,
) -> str:
    status = "DOCKED" if state.docked else ("DOCKING" if state.docking else "APPROACH")
    lines = [
        f"== {title} ==",
        f"status     : {status}",
        f"distance   : {state.distance:+8.3f} m",
        f"speed      : {state.speed:+8.3f} m/s",
        f"axial  (y) : {state.axial_distance:+8.3f} m   closing {state.axial_speed:+7.3f} m/s",
        f"radial     : {state.radial_distance:+8.3f} m   rate    {state.radial_speed:+7.3f} m/s",
        f"position   : [{state.position[0]:+7.3f}, {state.position[1]:+7.3f}, {state.position[2]:+7.3f}]",
        f"velocity   : [{state.velocity[0]:+7.3f}, {state.velocity[1]:+7.3f}, {state.velocity[2]:+7.3f}]",
    ]
    if desired_y is not None:
        lines.append(f"waypoint y : {desired_y:+8.3f} m")
    if action is not None:
        lines.append(
            f"action acc : [{action[0]:+6.3f}, {action[1]:+6.3f}, {action[2]:+6.3f}]"
        )
    if extra_lines:
        lines.append("-" * 48)
        lines.extend(extra_lines)
    lines.append("-" * 48)
    # Tiny ASCII approach meter along axial distance (0..40m).
    gauge_max = 40.0
    filled = int(max(0.0, min(gauge_max, state.axial_distance)) / gauge_max * 30)
    meter = "#" * filled + "-" * (30 - filled)
    lines.append(f"axis meter : |{meter}| port")
    return "\n".join(lines)


def render_hud(
    state: RelativeState,
    *,
    clear: bool = True,
    **kwargs,
) -> None:
    if clear:
        _clear()
    print(format_hud(state, **kwargs), flush=True)


def live_loop(get_state, hz: float = 4.0, **kwargs) -> None:
    period = 1.0 / hz
    try:
        while True:
            t0 = time.time()
            state = get_state()
            if state is None:
                print("Waiting for docking ports / target...", flush=True)
            else:
                render_hud(state, **kwargs)
                if state.docked:
                    print("Docked. HUD stopped.")
                    break
            dt = time.time() - t0
            time.sleep(max(0.0, period - dt))
    except KeyboardInterrupt:
        print("\nHUD stopped.")
