#!/usr/bin/env python
"""Evaluate a trained PPO policy vs the PD baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rendezvous.env import RendezvousEnv, run_pd_episode
from rendezvous.gym_env import DockingGymEnv
from rendezvous.pd_controller import PDApproachController
from rendezvous.residual_gym_env import ResidualDockingGymEnv


def eval_ppo(
    model_path: Path,
    vecnorm_path: Path,
    *,
    residual: bool,
    n: int = 30,
    seed: int = 100,
) -> dict:
    def _make():
        if residual:
            return ResidualDockingGymEnv(max_steps=800)
        return DockingGymEnv(max_steps=800)

    venv = DummyVecEnv([_make])
    venv = VecNormalize.load(str(vecnorm_path), venv)
    venv.training = False
    venv.norm_reward = False
    model = PPO.load(str(model_path), env=venv)

    successes = 0
    crashes = 0
    losts = 0
    returns = []
    distances = []
    times = []
    for i in range(n):
        raw_env = venv.envs[0]
        while hasattr(raw_env, "env"):
            raw_env = raw_env.env
        raw_env.reset(seed=seed + i)
        obs = venv.reset()
        done = False
        ep_ret = 0.0
        info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, dones, infos = venv.step(action)
            ep_ret += float(reward[0])
            done = bool(dones[0])
            info = infos[0]
        returns.append(ep_ret)
        successes += int(bool(info.get("success", False)))
        crashes += int(bool(info.get("crashed", False)))
        losts += int(bool(info.get("lost", False)))
        distances.append(float(info.get("distance", np.nan)))
        times.append(float(info.get("t", 0.0)))
    return {
        "agent": "ppo_residual" if residual else "ppo",
        "n": n,
        "success_rate": successes / n,
        "crash_rate": crashes / n,
        "lost_rate": losts / n,
        "mean_return": float(np.mean(returns)),
        "mean_final_distance": float(np.nanmean(distances)),
        "mean_time": float(np.mean(times)),
    }


def eval_pd(n: int = 30, seed: int = 100) -> dict:
    successes = 0
    crashes = 0
    returns = []
    distances = []
    times = []
    for i in range(n):
        env = RendezvousEnv(max_steps=800)
        result = run_pd_episode(
            env, PDApproachController(), seed=seed + i, render_every=0
        )
        successes += int(result["success"])
        crashes += int(result["crashed"])
        returns.append(result["total_reward"])
        distances.append(result["final_distance"])
        times.append(result["t"])
    return {
        "agent": "pd",
        "n": n,
        "success_rate": successes / n,
        "crash_rate": crashes / n,
        "mean_return": float(np.mean(returns)),
        "mean_final_distance": float(np.nanmean(distances)),
        "mean_time": float(np.mean(times)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "runs" / "ppo_residual"),
    )
    parser.add_argument("--residual", action="store_true", default=True)
    parser.add_argument("--no-residual", action="store_true")
    parser.add_argument("--n", type=int, default=30)
    args = parser.parse_args()
    residual = not args.no_residual
    run_dir = Path(args.run_dir)
    model = run_dir / "ppo_docking_final.zip"
    vec = run_dir / "vecnormalize.pkl"
    if not model.exists():
        print(f"missing model: {model}")
        return 1

    pd_stats = eval_pd(n=args.n)
    ppo_stats = eval_ppo(model, vec, residual=residual, n=args.n)
    out = {"pd": pd_stats, "learned": ppo_stats}
    print(json.dumps(out, indent=2))
    (run_dir / "compare_pd_ppo.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
