#!/usr/bin/env python
"""Batch: mock PD episode + optional kRPC capability probe."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rendezvous.env import RendezvousEnv, run_pd_episode
from rendezvous.krpc_backend import KrpcUnavailable, acquire_handles, connect
from rendezvous.pd_controller import PDApproachController


def probe_krpc() -> None:
    print("\n=== kRPC probe ===")
    try:
        conn = connect(name="Rendezvous Probe")
    except KrpcUnavailable as exc:
        print(f"offline: {exc}")
        return

    sc = conn.space_center
    print(f"kRPC {conn.krpc.get_status().version}")
    for v in sc.vessels:
        n_ports = len(v.parts.docking_ports)
        n_rcs = len(v.parts.rcs)
        print(f"  vessel={v.name!r} sit={v.situation} ports={n_ports} rcs={n_rcs}")
    try:
        handles = acquire_handles(conn=conn)
        print(
            f"docking pair ready: {handles.vessel.name} -> "
            f"{handles.target_port.part.vessel.name}"
        )
        print("可以运行: python .demo/rendezvous/run_krpc_hud.py")
        print("可以运行: python .demo/rendezvous/run_krpc_approach.py")
    except KrpcUnavailable as exc:
        print(f"docking pair NOT ready: {exc}")
        print("离线 PD demo 仍可完整演示 RL 观测/控制/奖励闭环。")
    conn.close()


def main() -> int:
    print("=== 1) Mock PD approach (RL-ready env) ===")
    env = RendezvousEnv()
    result = run_pd_episode(env, PDApproachController(), seed=1, render_every=30)
    print(
        f"\nmock result: success={result['success']} t={result['t']:.1f}s "
        f"return={result['total_reward']:.1f}"
    )
    probe_krpc()
    print("\n=== 3) Virtual-target HUD hint ===")
    print("python .demo/rendezvous/run_virtual_target_hud.py --duration 15")
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
