#!/usr/bin/env python
"""Live kRPC PD approach controller (needs two vessels with docking ports)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rendezvous.krpc_backend import KrpcUnavailable, run_pd_approach_krpc


def main() -> int:
    parser = argparse.ArgumentParser(description="kRPC PD docking approach")
    parser.add_argument("--duration", type=float, default=180.0)
    parser.add_argument("--dt", type=float, default=0.25)
    parser.add_argument("--accel-scale", type=float, default=0.5)
    args = parser.parse_args()

    try:
        result = run_pd_approach_krpc(
            duration=args.duration,
            dt=args.dt,
            accel_scale=args.accel_scale,
        )
    except KrpcUnavailable as exc:
        print(f"[kRPC approach] {exc}")
        print(
            "当前存档只有一艘带对接端口的船时无法实机对接。\n"
            "请先准备双船对接场景，或先跑离线 demo:\n"
            "  python .demo/rendezvous/run_mock_approach.py"
        )
        return 2

    print(
        f"done success={result['success']} steps={result['steps']} "
        f"elapsed={result['elapsed']:.1f}s "
        f"{result['chaser']} -> {result['target_vessel']}"
    )
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
