"""
对接交会原型入口 — 相对状态观测 + 简单接近控制器 + 只读 HUD。

用法:
  python run_docking_demo.py              # 默认：打印一次观测 + 启动 HUD
  python run_docking_demo.py --hud-only   # 只跑相对导航 HUD
  python run_docking_demo.py --approach   # 运行接近控制器
  python run_docking_demo.py --approach --no-auto-setup
  python run_docking_demo.py --obs-once   # 只采样一次观测并退出
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 保证从任意 cwd 运行都能导入同目录模块
sys.path.insert(0, str(Path(__file__).resolve().parent))

from docking_approach import run_approach
from docking_common import DockingSetupError, connect, die, list_dockable_vessels, resolve_ports
from docking_hud import make_step_printer, run_hud_loop
from docking_obs import observation_space_spec, observation_to_vector, read_observation


def probe_scene(sc) -> None:
    dockable = list_dockable_vessels(sc)
    print(f"场景飞船数: {len(list(sc.vessels))}")
    print(f"带可用对接口的飞船: {len(dockable)}")
    for v, ports in dockable:
        details = []
        for p in ports:
            try:
                details.append(f"{p.part.title}[{p.state}]")
            except Exception as exc:
                details.append(f"?({exc})")
        print(f"  - {v.name}: {', '.join(details)}")
    print(f"target_vessel: {sc.target_vessel}")
    print(f"target_docking_port: {sc.target_docking_port}")
    try:
        av = sc.active_vessel
        cp = av.parts.controlling.docking_port
        print(f"active: {av.name}, controlling_docking_port: {cp}")
    except Exception as exc:
        print(f"active vessel: 不可用 ({exc})")


def main() -> None:
    parser = argparse.ArgumentParser(description="kRPC 对接相对状态 / 接近控制原型")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hud-only", action="store_true", help="只运行相对导航 HUD")
    mode.add_argument("--approach", action="store_true", help="运行简单接近控制器")
    mode.add_argument("--obs-once", action="store_true", help="只采样一次观测 JSON")
    parser.add_argument(
        "--no-auto-setup",
        action="store_true",
        help="不自动寻找双船/设目标（需已手动 Control From Here + Target）",
    )
    parser.add_argument("--interval", type=float, default=0.5, help="HUD 刷新间隔秒")
    parser.add_argument("--frames", type=int, default=None, help="HUD 最多帧数（默认无限）")
    parser.add_argument("--max-speed", type=float, default=1.5, help="接近限速 m/s")
    parser.add_argument("--timeout", type=float, default=600.0, help="接近总超时秒")
    parser.add_argument("--wait", action="store_true", help="HUD 模式下端口未就绪时等待")
    args = parser.parse_args()
    auto_setup = not args.no_auto_setup

    print("连接 kRPC...")
    try:
        conn = connect(name="Docking Demo")
    except DockingSetupError as exc:
        die(str(exc))

    sc = conn.space_center
    print(f"kRPC {conn.krpc.get_status().version}, UT={sc.ut:.1f}")
    probe_scene(sc)
    print("观测向量规格:", json.dumps(observation_space_spec(), ensure_ascii=False))

    try:
        if args.obs_once:
            try:
                current, target = resolve_ports(sc, auto_setup=auto_setup, verbose=True)
            except DockingSetupError as exc:
                die(str(exc))
            obs = read_observation(sc, current, target)
            # numpy 不可直接 JSON，转 list
            payload = {
                k: (v.tolist() if hasattr(v, "tolist") else v)
                for k, v in obs.items()
                if k not in ("rel_pos", "rel_vel")
            }
            vec = observation_to_vector(obs)
            payload["obs_vector"] = vec.tolist() if vec is not None else None
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return

        if args.approach:
            print("\n=== 接近控制器 ===")
            print("安全提示: 将使用 RCS + autopilot；请确保有 mono-prop 且场景适合对接。")
            try:
                phase = run_approach(
                    conn,
                    auto_setup=auto_setup,
                    max_speed=args.max_speed,
                    total_timeout=args.timeout,
                    hud_callback=make_step_printer(every=5),
                )
            except DockingSetupError as exc:
                die(str(exc))
            print(f"\n结束阶段: {phase.value}")
            if phase.value == "docked":
                print("对接成功。")
            elif phase.value == "failed":
                print("接近失败（见上方阶段信息）。代码路径已跑通；请检查场景前置条件。")
            return

        # 默认或 --hud-only：HUD
        print("\n=== 相对导航 HUD ===")
        try:
            run_hud_loop(
                conn,
                auto_setup=auto_setup,
                interval=args.interval,
                max_frames=args.frames if args.frames is not None else (None if args.hud_only or args.wait else 20),
                require_ports=not args.wait,
            )
        except DockingSetupError as exc:
            die(str(exc))
    finally:
        conn.close()
        print("已断开 kRPC。")


if __name__ == "__main__":
    main()
