#!/usr/bin/env python
"""Quick self-check for relative nav + mock PD env."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rendezvous.env import RendezvousEnv, run_pd_episode
from rendezvous.pd_controller import PDApproachController
from rendezvous.relative_nav import compute_relative_state


def test_relative_decomposition() -> None:
    s = compute_relative_state((3.0, 10.0, 4.0), (0.1, -0.5, 0.0))
    assert abs(s.axial_distance - 10.0) < 1e-9
    assert abs(s.radial_distance - 5.0) < 1e-9
    assert abs(s.distance - np.sqrt(9 + 100 + 16)) < 1e-9
    print("relative_nav OK")


def test_pd_success_rate(n: int = 5) -> None:
    ok = 0
    for seed in range(n):
        env = RendezvousEnv(max_steps=4000)
        result = run_pd_episode(
            env, PDApproachController(hold_distance=8.0), seed=seed, render_every=0
        )
        print(
            f"  seed={seed} success={result['success']} "
            f"crash={result['crashed']} t={result['t']:.1f}s "
            f"d_final={result['final_distance']:.3f}"
        )
        ok += int(result["success"])
    print(f"PD success {ok}/{n}")
    if ok < n:
        raise SystemExit(1)


if __name__ == "__main__":
    test_relative_decomposition()
    test_pd_success_rate()
    print("all checks passed")
