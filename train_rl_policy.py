#!/usr/bin/env python3
r"""
DOFBOT-SE 强化学习策略训练与消融曲线导出流水线 (PPO / SAC + Domain Randomization)
================================================================================
使用 Stable-Baselines3 在 MuJoCo 数字孪生环境中训练避障末端到达策略，
自动记录每个评估周期的成功率 (Success Rate)、末端残差距离 (Final Distance mm) 与碰撞率，
并生成可直接放入简历作品集 / 实验报告的高清收敛曲线 `docs/rl_training_curve.png`！

运行方式：
  E:\pythonnew\python.exe train_rl_policy.py --algo ppo --timesteps 40960
  E:\pythonnew\python.exe train_rl_policy.py --algo sac --timesteps 30000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from rl.dofbot_env import DofbotObstacleReachEnv


BASE_DIR = Path(__file__).resolve().parent
CKPT_DIR = BASE_DIR / "checkpoints"
DOCS_DIR = BASE_DIR / "docs"


class MetricsEvalCallback(BaseCallback):
    """周期性在独立测试环境上做确定性评估，记录成功率、末端定位误差与平均回报。"""

    def __init__(self, eval_env: DofbotObstacleReachEnv, eval_freq: int = 4096, n_eval_episodes: int = 24) -> None:
        super().__init__(verbose=0)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval = n_eval_episodes
        self.history: List[Dict[str, float]] = []

    def _run_eval(self, step_num: int) -> None:
        successes = 0
        collisions = 0
        final_dists_mm: List[float] = []
        ep_rewards: List[float] = []

        for ep in range(self.n_eval):
            obs, _ = self.eval_env.reset(seed=1000 + ep)
            done = False
            ep_rew = 0.0
            ep_col = False
            info = {}
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = self.eval_env.step(action)
                ep_rew += float(r)
                if info.get("collided", False):
                    ep_col = True
                done = term or trunc

            if info.get("is_success", False):
                successes += 1
            if ep_col:
                collisions += 1
            final_dists_mm.append(float(info.get("distance_m", 0.1)) * 1000.0)
            ep_rewards.append(ep_rew)

        rec = {
            "timesteps": int(step_num),
            "success_rate": round(successes / float(self.n_eval) * 100.0, 2),
            "collision_rate": round(collisions / float(self.n_eval) * 100.0, 2),
            "mean_final_dist_mm": round(float(np.mean(final_dists_mm)), 2),
            "mean_reward": round(float(np.mean(ep_rewards)), 2),
        }
        self.history.append(rec)
        print(
            f"  [Eval @ {step_num:6d} steps] Success={rec['success_rate']:5.1f}% | "
            f"MeanDist={rec['mean_final_dist_mm']:5.1f}mm | Collision={rec['collision_rate']:4.1f}% | "
            f"Reward={rec['mean_reward']:+6.2f}"
        )

    def _on_training_start(self) -> None:
        self._run_eval(0)

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq == 0:
            self._run_eval(self.num_timesteps)
        return True


def plot_training_curves(history: List[Dict[str, float]], algo_name: str, out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    steps = [h["timesteps"] / 1000.0 for h in history]
    sr = [h["success_rate"] for h in history]
    dist = [h["mean_final_dist_mm"] for h in history]
    rew = [h["mean_reward"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3), dpi=160)
    fig.patch.set_facecolor("#F8FAFC")

    # 1. Success Rate (%)
    ax = axes[0]
    ax.plot(steps, sr, marker="o", linewidth=2.4, color="#0EA5E9", label=f"{algo_name.upper()} + DR")
    ax.axhline(90.0, linestyle="--", color="#10B981", linewidth=1.2, label="90% Target")
    ax.fill_between(steps, sr, alpha=0.14, color="#0EA5E9")
    ax.set_title("Obstacle-Avoidance Reach Success Rate", fontsize=11, fontweight="bold")
    ax.set_xlabel("Environment Timesteps (k)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(-2, 105)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")

    # 2. Terminal TCP Position Error (mm)
    ax = axes[1]
    ax.plot(steps, dist, marker="s", linewidth=2.4, color="#F97316", label="Terminal TCP Error")
    ax.axhline(18.0, linestyle="--", color="#64748B", linewidth=1.2, label="Reach Threshold (18mm)")
    ax.set_title("Mean Terminal TCP Error (mm)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Environment Timesteps (k)")
    ax.set_ylabel("Euclidean Error (mm)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")

    # 3. Episode Cumulative Reward
    ax = axes[2]
    ax.plot(steps, rew, marker="^", linewidth=2.4, color="#8B5CF6", label="Shaped Return")
    ax.set_title("Mean Evaluation Episode Return", fontsize=11, fontweight="bold")
    ax.set_xlabel("Environment Timesteps (k)")
    ax.set_ylabel("Episode Return")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")

    fig.suptitle(
        f"DOFBOT-SE MuJoCo Digital Twin — {algo_name.upper()} Policy Learning Curve (with Domain Randomization)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(str(out_png), bbox_inches="tight")
    plt.close(fig)


def train(algo: str = "ppo", timesteps: int = 36864, seed: int = 42, device: str = "cpu") -> Path:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    train_env = Monitor(DofbotObstacleReachEnv(domain_randomization=True))
    eval_env = DofbotObstacleReachEnv(domain_randomization=False)

    eval_freq = max(2048, timesteps // 9)
    cb = MetricsEvalCallback(eval_env, eval_freq=eval_freq, n_eval_episodes=24)

    print(f"[RL-Train] 启动 {algo.upper()} 训练 (timesteps={timesteps}, device={device}, DomainRandomization=ON)...")
    t0 = time.perf_counter()

    if algo.lower() == "sac":
        model = SAC(
            "MlpPolicy",
            train_env,
            learning_rate=3e-4,
            buffer_size=80_000,
            batch_size=256,
            gamma=0.98,
            tau=0.01,
            policy_kwargs={"net_arch": [256, 256]},
            seed=seed,
            device=device,
            verbose=0,
        )
    else:
        # MLP PPO on low-dim MuJoCo state runs fastest on CPU (zero GPU transfer overhead!)
        model = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=128,
            n_epochs=10,
            gamma=0.98,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.004,
            policy_kwargs={"net_arch": dict(pi=[192, 192], vf=[192, 192])},
            seed=seed,
            device=device,
            verbose=0,
        )

    model.learn(total_timesteps=timesteps, callback=cb)
    # 末尾确保补记最终步评估
    if not cb.history or cb.history[-1]["timesteps"] != model.num_timesteps:
        cb._run_eval(model.num_timesteps)

    elapsed = time.perf_counter() - t0
    ckpt_path = CKPT_DIR / f"{algo.lower()}_dofbot_sim2real.zip"
    model.save(str(ckpt_path))

    metrics_path = DOCS_DIR / "rl_training_metrics.json"
    metrics_path.write_text(json.dumps(cb.history, indent=2, ensure_ascii=False), encoding="utf-8")

    curve_png = DOCS_DIR / "rl_training_curve.png"
    plot_training_curves(cb.history, algo, curve_png)

    train_env.close()
    eval_env.close()

    print(f"[RL-Train] 完成！耗时 {elapsed:.1f}s | 权重保存至: {ckpt_path}")
    print(f"[RL-Train] 训练曲线图已导出至: {curve_png}")
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="DOFBOT-SE MuJoCo PPO/SAC 强化学习策略训练器")
    parser.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    parser.add_argument("--timesteps", type=int, default=36864)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu", help="MLP 策略推荐 cpu（比小批量 CUDA 拷贝更快），也可选 cuda")
    args = parser.parse_args()
    train(algo=args.algo, timesteps=args.timesteps, seed=args.seed, device=args.device)


if __name__ == "__main__":
    main()
