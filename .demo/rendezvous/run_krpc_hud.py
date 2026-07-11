#!/usr/bin/env python
"""Live kRPC docking relative-navigation HUD."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rendezvous.hud import render_hud
from rendezvous.krpc_backend import (
    KrpcUnavailable,
    acquire_handles,
    read_relative_state,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="kRPC docking relative nav HUD")
    parser.add_argument("--hz", type=float, default=4.0)
    parser.add_argument("--duration", type=float, default=0.0, help="0 = until Ctrl+C")
    args = parser.parse_args()

    try:
        handles = acquire_handles()
    except KrpcUnavailable as exc:
        print(f"[kRPC HUD] {exc}")
        print(
            "需要：KSP 已加载飞行场景，活动船有对接端口，"
            "且存在/已选定目标对接端口。"
        )
        return 2

    print(
        f"chaser={handles.vessel.name}  "
        f"target={handles.target_port.part.vessel.name}"
    )
    period = 1.0 / args.hz
    t0 = time.time()
    try:
        while True:
            if args.duration > 0 and time.time() - t0 > args.duration:
                break
            state = read_relative_state(handles)
            render_hud(
                state,
                title="kRPC Docking HUD",
                extra_lines=[
                    f"chaser : {handles.vessel.name}",
                    f"target : {handles.target_port.part.vessel.name}",
                    f"port   : {handles.chaser_port.part.title} -> {handles.target_port.part.title}",
                ],
            )
            if state.docked:
                print("Docked!")
                break
            time.sleep(period)
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
