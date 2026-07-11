#!/usr/bin/env python
"""Offline PD approach demo (no KSP required)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running as a script: python run_mock_approach.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rendezvous.env import RendezvousEnv, run_pd_episode
from rendezvous.hud import format_hud
from rendezvous.pd_controller import PDApproachController


def main() -> int:
    parser = argparse.ArgumentParser(description="Mock docking PD approach demo")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hold-distance", type=float, default=8.0)
    parser.add_argument("--render-every", type=int, default=25)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    env = RendezvousEnv(max_steps=3000)
    controller = PDApproachController(hold_distance=args.hold_distance)

    print("=== Mock Rendezvous / Docking PD Demo ===")
    print("obs = [x,y,z,vx,vy,vz] in target docking frame")
    print("act = [ax,ay,az] acceleration command")
    print()

    result = run_pd_episode(
        env,
        controller=controller,
        seed=args.seed,
        render_every=args.render_every,
    )

    final_state = env.sim.state()
    print()
    print(format_hud(final_state, title="Final State", clear=False))
    print()
    print(
        f"result: success={result['success']} crashed={result['crashed']} "
        f"t={result['t']:.1f}s steps={result['steps']} "
        f"return={result['total_reward']:.1f}"
    )

    if args.json_out:
        payload = {k: v for k, v in result.items() if k != "history"}
        payload["history_len"] = len(result["history"])
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {args.json_out}")

    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
