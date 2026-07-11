#!/usr/bin/env python
"""Train PPO on the mock docking environment and save a learning curve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rendezvous.gym_env import DockingGymEnv
from rendezvous.residual_gym_env import ResidualDockingGymEnv


class SuccessRateCallback(BaseCallback):
    """Track episodic success rate during training."""

    def __init__(self, window: int = 50, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.window = window
        self.successes: list[float] = []
        self.timesteps: list[int] = []
        self.episode_rewards: list[float] = []
        self.reward_timesteps: list[int] = []
        self._ep_success: list[float] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self.episode_rewards.append(float(info["episode"]["r"]))
                self.reward_timesteps.append(self.num_timesteps)
                success = float(info.get("success", 0.0))
                self._ep_success.append(success)
                if len(self._ep_success) >= self.window:
                    rate = float(np.mean(self._ep_success[-self.window :]))
                    self.successes.append(rate)
                    self.timesteps.append(self.num_timesteps)
        return True


def make_env(seed: int, max_steps: int, residual: bool, log_dir: Path | None = None):
    def _thunk():
        if residual:
            env = ResidualDockingGymEnv(max_steps=max_steps)
        else:
            env = DockingGymEnv(max_steps=max_steps)
        env.reset(seed=seed)
        keywords = ("success", "crashed", "lost", "distance")
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            env = Monitor(
                env,
                filename=str(log_dir / "monitor"),
                info_keywords=keywords,
            )
        else:
            env = Monitor(env, info_keywords=keywords)
        return env

    return _thunk


def moving_average(x: np.ndarray, w: int) -> np.ndarray:
    if len(x) == 0:
        return x
    w = max(1, min(w, len(x)))
    return np.convolve(x, np.ones(w) / w, mode="valid")


def plot_curves(
    out_dir: Path,
    reward_t: list[int],
    rewards: list[float],
    success_t: list[int],
    successes: list[float],
    eval_timesteps: list[int],
    eval_means: list[float],
    eval_success: list[float],
) -> Path:
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=False)
    fig.suptitle(
        "PPO Docking Approach — Learning Curves",
        fontsize=13,
    )

    if rewards:
        r = np.asarray(rewards, dtype=np.float64)
        t = np.asarray(reward_t, dtype=np.float64)
        axes[0].plot(t, r, color="0.75", linewidth=0.8, label="episode return")
        ma = moving_average(r, 30)
        axes[0].plot(t[len(t) - len(ma) :], ma, color="C0", linewidth=2, label="MA(30)")
    axes[0].set_ylabel("Return")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, alpha=0.3)

    if successes:
        axes[1].plot(success_t, successes, color="C2", linewidth=2)
    axes[1].set_ylabel(f"Success rate (window)")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(True, alpha=0.3)

    if eval_timesteps:
        axes[2].plot(eval_timesteps, eval_means, color="C1", marker="o", label="eval mean return")
        ax2b = axes[2].twinx()
        ax2b.plot(eval_timesteps, eval_success, color="C3", marker="s", label="eval success")
        ax2b.set_ylabel("Eval success")
        ax2b.set_ylim(-0.05, 1.05)
        axes[2].set_ylabel("Eval return")
        lines, labels = axes[2].get_legend_handles_labels()
        lines2, labels2 = ax2b.get_legend_handles_labels()
        axes[2].legend(lines + lines2, labels + labels2, loc="lower right")
    axes[2].set_xlabel("Timesteps")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    path = out_dir / "learning_curve.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def evaluate_policy(model: PPO, vec_env: VecNormalize, n_episodes: int = 20) -> dict:
    successes = 0
    crashes = 0
    returns = []
    distances = []
    for ep in range(n_episodes):
        obs = vec_env.reset()
        done = False
        ep_ret = 0.0
        last_info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, dones, infos = vec_env.step(action)
            ep_ret += float(reward[0])
            done = bool(dones[0])
            last_info = infos[0]
        returns.append(ep_ret)
        successes += int(bool(last_info.get("success", False)))
        crashes += int(bool(last_info.get("crashed", False)))
        distances.append(float(last_info.get("distance", np.nan)))
    return {
        "n_episodes": n_episodes,
        "success_rate": successes / n_episodes,
        "crash_rate": crashes / n_episodes,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_final_distance": float(np.nanmean(distances)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PPO on docking env")
    parser.add_argument("--timesteps", type=int, default=150_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument(
        "--residual",
        action="store_true",
        help="Learn residual correction on top of PD baseline",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="",
    )
    args = parser.parse_args()

    if not args.out_dir:
        tag = "ppo_residual" if args.residual else "ppo"
        args.out_dir = str(Path(__file__).resolve().parent / "runs" / tag)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_env = DummyVecEnv(
        [make_env(args.seed, args.max_steps, args.residual, out_dir / "monitor")]
    )
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_env = DummyVecEnv(
        [make_env(args.seed + 100, args.max_steps, args.residual)]
    )
    eval_env = VecNormalize(
        eval_env, training=False, norm_obs=True, norm_reward=False, clip_obs=10.0
    )

    success_cb = SuccessRateCallback(window=40)
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(out_dir / "best"),
        log_path=str(out_dir / "eval"),
        eval_freq=5_000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    model = PPO(
        "MlpPolicy",
        train_env,
        verbose=1,
        seed=args.seed,
        device="cpu",
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        tensorboard_log=None,
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
    )

    print(
        f"Training PPO ({'residual-on-PD' if args.residual else 'from-scratch'}) "
        f"for {args.timesteps} timesteps -> {out_dir}"
    )

    # Keep eval obs stats in sync with training env.
    class SyncNormCallback(BaseCallback):
        def _on_step(self) -> bool:
            if self.num_timesteps % 2048 == 0:
                eval_env.obs_rms = train_env.obs_rms
            return True

    model.learn(
        total_timesteps=args.timesteps,
        callback=[success_cb, eval_cb, SyncNormCallback()],
        progress_bar=False,
    )

    model.save(str(out_dir / "ppo_docking_final"))
    train_env.save(str(out_dir / "vecnormalize.pkl"))

    # Load eval results written by EvalCallback.
    eval_npz = out_dir / "eval" / "evaluations.npz"
    eval_timesteps: list[int] = []
    eval_means: list[float] = []
    eval_success: list[float] = []
    if eval_npz.exists():
        data = np.load(eval_npz)
        eval_timesteps = [int(x) for x in data["timesteps"]]
        eval_means = [float(x) for x in data["results"].mean(axis=1)]
        # success isn't in default EvalCallback — recompute quickly below.

    # Final deterministic evaluation with synced stats.
    eval_env.obs_rms = train_env.obs_rms
    eval_env.training = False
    metrics = evaluate_policy(model, eval_env, n_episodes=30)
    print("Final eval:", metrics)

    # Estimate eval success over training by rolling short evals on saved checkpoints is heavy;
    # instead derive a proxy from training success callback and final metrics.
    if eval_timesteps:
        # Place final success at last eval point for the twin axis visual.
        eval_success = [float("nan")] * (len(eval_timesteps) - 1) + [metrics["success_rate"]]

    curve_path = plot_curves(
        out_dir,
        success_cb.reward_timesteps,
        success_cb.episode_rewards,
        success_cb.timesteps,
        success_cb.successes,
        eval_timesteps,
        eval_means,
        eval_success,
    )

    summary = {
        "timesteps": args.timesteps,
        "seed": args.seed,
        "residual": bool(args.residual),
        "final_eval": metrics,
        "n_train_episodes": len(success_cb.episode_rewards),
        "last_window_success_rate": success_cb.successes[-1] if success_cb.successes else None,
        "learning_curve": str(curve_path),
        "model": str(out_dir / "ppo_docking_final.zip"),
        "vecnormalize": str(out_dir / "vecnormalize.pkl"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Learning curve saved: {curve_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
