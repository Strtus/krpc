"""对接相对导航 HUD — Windows 友好，纯 print（不依赖 curses）。"""
from __future__ import annotations

import time
from typing import Any, Optional

from docking_common import DockingSetupError, resolve_ports
from docking_obs import observation_to_vector, read_observation


def format_nav_table(obs: dict) -> str:
    """生成类似官方 DockingGuidance 的导航表。"""
    if not obs.get("ok"):
        return f"[HUD] 等待有效观测: {obs.get('reason', 'unknown')}"

    lines = [
        "-- Docking Guidance (print HUD) --",
        f"Current ship: {obs['chase_vessel'][:40]}",
        f"Current port: {obs['chase_port'][:40]}",
        f"Target ship:  {obs['target_vessel'][:40]}",
        f"Target port:  {obs['target_port'][:40]}",
        f"Status: {obs['port_state']}  UT={obs['ut']:.1f}",
        "          +---------------------------+",
        "          |  Distance  |  Speed       |",
        "+---------+------------+--------------+",
        "|         |  {:>+6.2f} m  |  {:>+6.2f} m/s  |".format(
            obs["distance"], obs["speed"]
        ),
        "|   Axial |  {:>+6.2f} m  |  {:>+6.2f} m/s  |".format(
            obs["axial_distance"], obs["axial_speed"]
        ),
        "|  Radial |  {:>+6.2f} m  |  {:>+6.2f} m/s  |".format(
            obs["radial_distance"], obs["radial_speed"]
        ),
        "+---------+------------+--------------+",
        "rel_pos (target RF): ({:+.2f}, {:+.2f}, {:+.2f})".format(
            obs["rel_pos_x"], obs["rel_pos_y"], obs["rel_pos_z"]
        ),
        "rel_vel (target RF): ({:+.2f}, {:+.2f}, {:+.2f})".format(
            obs["rel_vel_x"], obs["rel_vel_y"], obs["rel_vel_z"]
        ),
    ]
    vec = observation_to_vector(obs)
    if vec is not None:
        lines.append(f"obs_vector dim={len(vec)} (Gym-ready)")
    return "\n".join(lines)


def print_hud_once(obs: dict, clear: bool = True) -> None:
    """打印一帧 HUD。clear=True 时用空行分隔（Windows 控制台友好）。"""
    text = format_nav_table(obs)
    if clear:
        # 不依赖 ANSI clear，避免老终端问题；用分隔线刷新观感
        print("\n" + "=" * 56)
    print(text)


def run_hud_loop(
    conn,
    *,
    auto_setup: bool = True,
    interval: float = 0.5,
    max_frames: Optional[int] = None,
    require_ports: bool = True,
) -> None:
    """
    周期性打印相对导航表。

    require_ports=True 时，若无法获取端口则抛错退出；
    False 时持续等待（类似官方脚本）。
    """
    sc = conn.space_center
    current = None
    target = None

    if require_ports:
        current, target = resolve_ports(sc, auto_setup=auto_setup, verbose=True)
    else:
        try:
            current, target = resolve_ports(sc, auto_setup=auto_setup, verbose=True)
        except DockingSetupError as exc:
            print(str(exc))
            print("HUD 将等待端口就绪（Ctrl+C 退出）...")

    frame = 0
    try:
        while True:
            # 每帧刷新端口（允许用户中途手动设置）
            try:
                vessel = sc.active_vessel
                cur = vessel.parts.controlling.docking_port if vessel else None
                tgt = sc.target_docking_port
                if cur is not None:
                    current = cur
                if tgt is not None:
                    target = tgt
            except Exception:
                pass

            obs = read_observation(sc, current, target)
            print_hud_once(obs, clear=True)
            frame += 1
            if max_frames is not None and frame >= max_frames:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nHUD 已停止。")


def make_step_printer(every: int = 5):
    """供 approach 控制器回调：每隔 every 步打印一次简表。"""
    counter = {"n": 0}

    def _cb(obs: dict, controller: Any) -> None:
        counter["n"] += 1
        if counter["n"] % every != 0:
            return
        if not obs.get("ok"):
            print(f"  [hud] {obs.get('reason')}")
            return
        print(
            f"  [{controller.phase.value:8}] "
            f"dist={obs['distance']:+7.2f} axial={obs['axial_distance']:+7.2f} "
            f"radial={obs['radial_distance']:+7.2f} "
            f"v_ax={obs['axial_speed']:+5.2f} v_rad={obs['radial_speed']:+5.2f} "
            f"state={obs['port_state']}"
        )

    return _cb
