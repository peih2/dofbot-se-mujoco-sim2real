#!/usr/bin/env python3
"""
自动化多维定量消融实验与简历作品集图表生成脚本 (Quantitative Ablation Benchmarks)
================================================================================
一键运行 3 组严谨定量对比实验，生成真实实验数据 JSON (`docs/benchmark_summary.json`)
与出版级四宫格对比大图 (`docs/benchmark_dashboard.png`)，让简历上的每一个百分比和误差指标都有据可查！

实验 1：逆运动学精度对比 (60 组随机三维工作空间位姿)
  - 几何解析整数舵机量化解 (Analytical 1-deg Integer Quantized) vs 阻尼最小二乘雅可比连续解 (DLS Jacobian + Null-space)
实验 2：避障运动规划对比 (40 组跨障碍物 Pick-to-Place 任务)
  - 无避障直线插值 (Direct Line) vs 原始双向 RRT-Connect vs RRT-Connect + Shortcut 剪枝
实验 3：轨迹时间参数化动力学平滑度消融 (40 条避障路径)
  - 分段线性插值 (Piecewise Linear) vs 五次多项式样条 (Quintic Polynomial Spline) 的峰值角加速度与 RMS Jerk 对比
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from kinematics.dls_ik import DLSJacobianIKSolver
from planning.rrt_connect import BiRRTConnectPlanner
from planning.trajectory_smoother import QuinticTrajectoryGenerator, generate_linear_baseline
from sim.digital_twin import DofbotDigitalTwin, qpos5_to_servos_deg, servos_deg_to_qpos5


BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"


def run_all_benchmarks() -> dict:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    twin = DofbotDigitalTwin(render_w=640, render_h=480)
    ik = DLSJacobianIKSolver(twin)
    rrt = BiRRTConnectPlanner(twin, safety_margin_m=0.005, shortcut_iters=80, seed=2026)
    smoother = QuinticTrajectoryGenerator(max_joint_vel_rad_s=1.65)

    # ---------------- 实验 1：IK 定位精度与可操作度对比 (60 点) ----------------
    quant_errs_mm = []
    dls_errs_mm = []
    dls_iters = []
    for _ in range(60):
        tx = float(rng.uniform(-0.095, 0.095))
        ty = float(rng.uniform(0.155, 0.235))
        tz = float(rng.uniform(0.020, 0.095))
        target = np.array([tx, ty, tz], dtype=np.float64)

        sol = ik.solve(target, check_collision=False)
        if not sol.success and sol.pos_err_mm > 1.5:
            continue
        dls_errs_mm.append(sol.pos_err_mm)
        dls_iters.append(sol.iterations)

        # 对比整数舵机 1° 分辨率量化后的实际末端几何误差
        s5_int = qpos5_to_servos_deg(sol.q5_rad)
        q_quant = servos_deg_to_qpos5(s5_int)
        twin.kin_data.qpos[twin.arm_qpos_idx] = q_quant
        mujoco.mj_forward(twin.model, twin.kin_data)
        p_quant = twin.get_tcp_pos(twin.kin_data)
        quant_errs_mm.append(float(np.linalg.norm(p_quant - target)) * 1000.0)

    # ---------------- 实验 2 & 3：跨障碍物规划 + 五次样条平滑消融 (40 组) ----------------
    direct_collision_cnt = 0
    rrt_success_cnt = 0
    raw_lengths = []
    pruned_lengths = []
    plan_times_ms = []
    lin_jerks = []
    quin_jerks = []
    lin_accs = []
    quin_accs = []
    sample_traj_pair = None

    n_trials = 40
    for i in range(n_trials):
        ly = float(rng.uniform(0.170, 0.215))
        ry = float(rng.uniform(0.170, 0.215))
        ox = float(rng.uniform(-0.012, 0.012))
        oy = 0.5 * (ly + ry)
        twin.set_obstacle_pos([ox, oy, 0.055])

        q_start = ik.solve([-0.082, ly, 0.042], check_collision=False).q5_rad
        q_goal = ik.solve([0.082, ry, 0.042], check_collision=False).q5_rad

        res = rrt.plan(q_start, q_goal)
        if res.direct_line_collided:
            direct_collision_cnt += 1
        if res.success:
            rrt_success_cnt += 1
            raw_lengths.append(res.raw_path_length_rad)
            pruned_lengths.append(res.smoothed_path_length_rad)
            plan_times_ms.append(res.planning_time_ms)

            tr_quin = smoother.parameterize(res.smoothed_waypoints, dt=0.005)
            tr_lin = generate_linear_baseline(res.smoothed_waypoints, tr_quin.metrics.total_duration_s, dt=0.005)
            quin_jerks.append(tr_quin.metrics.rms_jerk_rad_s3)
            lin_jerks.append(tr_lin.metrics.rms_jerk_rad_s3)
            quin_accs.append(tr_quin.metrics.peak_acc_rad_s2)
            lin_accs.append(tr_lin.metrics.peak_acc_rad_s2)
            if sample_traj_pair is None and len(res.smoothed_waypoints) >= 2:
                sample_traj_pair = (tr_lin, tr_quin)

    path_reduction_pct = (1.0 - float(np.mean(pruned_lengths)) / max(1e-6, float(np.mean(raw_lengths)))) * 100.0
    jerk_reduction_pct = (1.0 - float(np.mean(quin_jerks)) / max(1e-6, float(np.mean(lin_jerks)))) * 100.0
    acc_reduction_pct = (1.0 - float(np.mean(quin_accs)) / max(1e-6, float(np.mean(lin_accs)))) * 100.0

    # 保存一张带三维规划轨迹球的数字孪生高清渲染图供 README 展示！
    twin.reset_scene()
    s_a = ik.solve([-0.078, 0.195, 0.055], check_collision=False).q5_rad
    s_b = ik.solve([0.078, 0.195, 0.055], check_collision=False).q5_rad
    demo_plan = rrt.plan(s_a, s_b)
    demo_tr = smoother.parameterize(demo_plan.smoothed_waypoints, dt=0.02)
    spheres = []
    for q in demo_tr.positions_rad[::2]:
        twin.kin_data.qpos[twin.arm_qpos_idx] = q
        mujoco.mj_forward(twin.model, twin.kin_data)
        spheres.append(twin.get_tcp_pos(twin.kin_data))
    twin.set_arm_qpos(demo_tr.positions_rad[len(demo_tr.positions_rad) // 2])
    hero_bgr = twin.render_bgr("overview_cam", width=960, height=600, waypoint_spheres_xyz=spheres)
    import cv2
    ok_enc, png_buf = cv2.imencode(".png", hero_bgr)
    if ok_enc:
        (DOCS_DIR / "digital_twin_rrt_hero.png").write_bytes(png_buf.tobytes())

    summary = {
        "ik_benchmark_n": len(dls_errs_mm),
        "dls_ik_rmse_mm": round(float(np.sqrt(np.mean(np.square(dls_errs_mm)))), 4),
        "dls_ik_mean_iters": round(float(np.mean(dls_iters)), 1),
        "servo_1deg_quantized_rmse_mm": round(float(np.sqrt(np.mean(np.square(quant_errs_mm)))), 2),
        "rrt_trials": n_trials,
        "direct_line_collision_rate_pct": round(direct_collision_cnt / float(n_trials) * 100.0, 1),
        "rrt_connect_success_rate_pct": round(rrt_success_cnt / float(n_trials) * 100.0, 1),
        "rrt_mean_time_ms": round(float(np.mean(plan_times_ms)), 2),
        "raw_rrt_path_rad": round(float(np.mean(raw_lengths)), 3),
        "shortcut_pruned_path_rad": round(float(np.mean(pruned_lengths)), 3),
        "shortcut_path_reduction_pct": round(path_reduction_pct, 1),
        "linear_rms_jerk_rad_s3": round(float(np.mean(lin_jerks)), 1),
        "quintic_rms_jerk_rad_s3": round(float(np.mean(quin_jerks)), 1),
        "jerk_reduction_pct": round(jerk_reduction_pct, 1),
        "peak_acc_reduction_pct": round(acc_reduction_pct, 1),
    }
    (DOCS_DIR / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ---------------- 绘制四宫格出版级消融实验面板 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=160)
    fig.patch.set_facecolor("#F8FAFC")

    # (A) IK Error Box/Bar Comparison
    ax = axes[0, 0]
    ax.boxplot([quant_errs_mm, dls_errs_mm], tick_labels=["1° Servo Quantized\n(Hardware Limit)", "DLS Jacobian + Nullspace\n(Continuous Twin)"], widths=0.45, patch_artist=True,
               boxprops=dict(facecolor="#BAE6FD", color="#0284C7"), medianprops=dict(color="#DC2626", linewidth=2))
    ax.set_title(f"(a) IK TCP Positioning Error (RMSE: {summary['dls_ik_rmse_mm']:.3f} mm)", fontweight="bold")
    ax.set_ylabel("TCP Euclidean Error (mm)")
    ax.grid(True, linestyle=":", alpha=0.6)

    # (B) RRT-Connect Path Pruning & Collision Rate
    ax = axes[0, 1]
    bars = ax.bar(
        ["Raw RRT-Connect", "RRT + Shortcut Pruned"],
        [summary["raw_rrt_path_rad"], summary["shortcut_pruned_path_rad"]],
        color=["#94A3B8", "#10B981"],
        width=0.46,
    )
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{b.get_height():.2f} rad", ha="center", fontweight="bold")
    ax.set_title(
        f"(b) C-Space Path Length (-{summary['shortcut_path_reduction_pct']:.1f}%, Mean {summary['rrt_mean_time_ms']:.1f} ms)",
        fontweight="bold",
    )
    ax.set_ylabel("5-DOF Path Length (rad)")
    ax.set_ylim(0, max(summary["raw_rrt_path_rad"] * 1.25, 1.0))
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    # (C) Joint Velocity Profile Comparison (Linear vs Quintic)
    ax = axes[1, 0]
    if sample_traj_pair is not None:
        tr_l, tr_q = sample_traj_pair
        ax.plot(tr_l.times_s, tr_l.velocities_rad_s[:, 0], "--", color="#EF4444", alpha=0.8, linewidth=1.8, label="Linear Interp (J1 dtheta/dt)")
        ax.plot(tr_q.times_s, tr_q.velocities_rad_s[:, 0], "-", color="#0284C7", linewidth=2.4, label="Quintic Spline (J1 C² Smooth)")
        ax.plot(tr_q.times_s, tr_q.velocities_rad_s[:, 1], "-", color="#8B5CF6", linewidth=2.0, label="Quintic Spline (J2 C² Smooth)")
    ax.set_title("(c) Joint Velocity Continuity (Piecewise Linear vs Quintic)", fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angular Velocity (rad/s)")
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.6)

    # (D) RMS Jerk & Peak Acceleration Reduction
    ax = axes[1, 1]
    x_idx = np.arange(2)
    w = 0.34
    ax.bar(x_idx - w / 2, [np.mean(lin_accs), summary["linear_rms_jerk_rad_s3"] / 10.0], width=w, color="#F97316", label="Piecewise Linear")
    ax.bar(x_idx + w / 2, [np.mean(quin_accs), summary["quintic_rms_jerk_rad_s3"] / 10.0], width=w, color="#0EA5E9", label="Quintic Polynomial")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"Peak Accel (rad/s²)\n[-{summary['peak_acc_reduction_pct']:.1f}%]", f"RMS Jerk (×10 rad/s³)\n[-{summary['jerk_reduction_pct']:.1f}%]"])
    ax.set_title("(d) Trajectory Smoothness Ablation (Accel & Jerk)", fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    fig.suptitle("DOFBOT-SE MuJoCo Digital Twin — Kinematics & Motion Planning Quantitative Ablation", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(str(DOCS_DIR / "benchmark_dashboard.png"), bbox_inches="tight")
    plt.close(fig)

    twin.close()
    print("[Benchmark OK]", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_all_benchmarks()
