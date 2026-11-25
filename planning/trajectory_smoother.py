"""
五次多项式时间参数化连续平滑轨迹生成器 (Piecewise Quintic Polynomial Trajectory)
=============================================================================
对比传统折线插值 (Piecewise Linear) 在路点处角速度突变、角加速度脉冲无穷大导致舵机抖动的问题，
本模块实现 C^2 连续的分段五次多项式插值：
  q(t) = a0 + a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5
满足：
  - 起止点零速度、零加速度 (v_start = v_end = 0, a_start = a_end = 0)，实现柔顺起停；
  - 中间路点采用保单调中心差分速度分配（当相邻段反向时自动置零防过冲！）；
  - 提供峰值角速度、峰值角加速度与均方根加加速度 (RMS Jerk) 定量评估接口，直接支撑消融对比实验。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


@dataclass
class TrajectoryMetrics:
    total_duration_s: float
    peak_vel_rad_s: float
    peak_acc_rad_s2: float
    rms_jerk_rad_s3: float


@dataclass
class SampledTrajectory:
    times_s: np.ndarray          # (N,)
    positions_rad: np.ndarray    # (N, D)
    velocities_rad_s: np.ndarray # (N, D)
    accelerations_rad_s2: np.ndarray  # (N, D)
    jerks_rad_s3: np.ndarray     # (N, D)
    metrics: TrajectoryMetrics


def _solve_quintic_coeffs(
    p0: np.ndarray,
    v0: np.ndarray,
    a0: np.ndarray,
    p1: np.ndarray,
    v1: np.ndarray,
    a1: np.ndarray,
    T: float,
) -> np.ndarray:
    """求解单段向量化五次多项式系数 [c0, c1, c2, c3, c4, c5]，形状 (6, D)。"""
    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T
    T5 = T4 * T

    c0 = p0
    c1 = v0
    c2 = 0.5 * a0
    h = p1 - p0
    c3 = (20.0 * h - (8.0 * v1 + 12.0 * v0) * T - (3.0 * a0 - a1) * T2) / (2.0 * T3)
    c4 = (-30.0 * h + (14.0 * v1 + 16.0 * v0) * T + (3.0 * a0 - 2.0 * a1) * T2) / (2.0 * T4)
    c5 = (12.0 * h - 6.0 * (v1 + v0) * T - (a0 - a1) * T2) / (2.0 * T5)
    return np.stack([c0, c1, c2, c3, c4, c5], axis=0)


class QuinticTrajectoryGenerator:
    def __init__(self, max_joint_vel_rad_s: float = 1.65, min_seg_time_s: float = 0.22) -> None:
        self.max_vel = max_joint_vel_rad_s
        self.min_seg_time = min_seg_time_s

    def parameterize(self, waypoints: Sequence[np.ndarray], dt: float = 0.02) -> SampledTrajectory:
        pts = np.array([np.asarray(w, dtype=np.float64) for w in waypoints], dtype=np.float64)
        n_pts, dof = pts.shape
        if n_pts < 2:
            raise ValueError("至少需要 2 个路点才能生成轨迹。")

        # 1. 按五次多项式速度放大系数 (1.875) 分配各段时长，确保峰值速度不超舵机物理上限
        seg_T: List[float] = []
        for k in range(n_pts - 1):
            dq_max = float(np.max(np.abs(pts[k + 1] - pts[k])))
            dur = max(self.min_seg_time, (1.875 * dq_max) / self.max_vel)
            seg_T.append(dur)

        # 2. 保单调中间路点速度估计（同号取调和平均，异号置零彻底消除过冲碰撞！）
        vels = np.zeros_like(pts)
        for k in range(1, n_pts - 1):
            s_prev = (pts[k] - pts[k - 1]) / seg_T[k - 1]
            s_next = (pts[k + 1] - pts[k]) / seg_T[k]
            same_dir = (s_prev * s_next) > 0.0
            vels[k] = np.where(same_dir, 0.5 * (s_prev + s_next), 0.0)

        accs = np.zeros_like(pts)

        # 3. 逐段计算五次多项式并按固定控制周期 dt 采样
        coeffs_list = [
            _solve_quintic_coeffs(pts[k], vels[k], accs[k], pts[k + 1], vels[k + 1], accs[k + 1], seg_T[k])
            for k in range(n_pts - 1)
        ]

        cum_t = np.concatenate([[0.0], np.cumsum(seg_T)])
        total_T = float(cum_t[-1])
        n_samples = max(3, int(round(total_T / dt)) + 1)
        t_grid = np.linspace(0.0, total_T, n_samples)

        q_out = np.zeros((n_samples, dof), dtype=np.float64)
        v_out = np.zeros((n_samples, dof), dtype=np.float64)
        a_out = np.zeros((n_samples, dof), dtype=np.float64)
        j_out = np.zeros((n_samples, dof), dtype=np.float64)

        for idx, t_val in enumerate(t_grid):
            seg_idx = min(n_pts - 2, max(0, int(np.searchsorted(cum_t, t_val, side="right") - 1)))
            tau = float(t_val - cum_t[seg_idx])
            c = coeffs_list[seg_idx]
            tau2 = tau * tau
            tau3 = tau2 * tau
            tau4 = tau3 * tau
            tau5 = tau4 * tau

            q_out[idx] = c[0] + c[1] * tau + c[2] * tau2 + c[3] * tau3 + c[4] * tau4 + c[5] * tau5
            v_out[idx] = c[1] + 2.0 * c[2] * tau + 3.0 * c[3] * tau2 + 4.0 * c[4] * tau3 + 5.0 * c[5] * tau4
            a_out[idx] = 2.0 * c[2] + 6.0 * c[3] * tau + 12.0 * c[4] * tau2 + 20.0 * c[5] * tau3
            j_out[idx] = 6.0 * c[3] + 24.0 * c[4] * tau + 60.0 * c[5] * tau2

        metrics = TrajectoryMetrics(
            total_duration_s=round(total_T, 3),
            peak_vel_rad_s=round(float(np.max(np.abs(v_out))), 3),
            peak_acc_rad_s2=round(float(np.max(np.abs(a_out))), 3),
            rms_jerk_rad_s3=round(float(np.sqrt(np.mean(j_out * j_out))), 3),
        )
        return SampledTrajectory(t_grid, q_out, v_out, a_out, j_out, metrics)


def generate_linear_baseline(waypoints: Sequence[np.ndarray], total_duration_s: float, dt: float = 0.02) -> SampledTrajectory:
    """生成相同总时长的分段线性插值基线轨迹（用于定量对比加速度尖峰与 Jerk 抖动）。"""
    pts = np.array([np.asarray(w, dtype=np.float64) for w in waypoints], dtype=np.float64)
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total_len = max(1e-6, float(np.sum(seg_lens)))
    seg_T = np.maximum(0.04, total_duration_s * (seg_lens / total_len))
    cum_t = np.concatenate([[0.0], np.cumsum(seg_T)])
    T_end = float(cum_t[-1])

    n_samples = max(5, int(round(T_end / dt)) + 1)
    t_grid = np.linspace(0.0, T_end, n_samples)
    dof = pts.shape[1]
    q_out = np.zeros((n_samples, dof), dtype=np.float64)

    for idx, t_val in enumerate(t_grid):
        seg_idx = min(len(pts) - 2, max(0, int(np.searchsorted(cum_t, t_val, side="right") - 1)))
        alpha = (t_val - cum_t[seg_idx]) / max(1e-6, seg_T[seg_idx])
        q_out[idx] = pts[seg_idx] + alpha * (pts[seg_idx + 1] - pts[seg_idx])

    dt_actual = float(t_grid[1] - t_grid[0])
    v_out = np.gradient(q_out, dt_actual, axis=0)
    a_out = np.gradient(v_out, dt_actual, axis=0)
    j_out = np.gradient(a_out, dt_actual, axis=0)

    metrics = TrajectoryMetrics(
        total_duration_s=round(T_end, 3),
        peak_vel_rad_s=round(float(np.max(np.abs(v_out))), 3),
        peak_acc_rad_s2=round(float(np.max(np.abs(a_out))), 3),
        rms_jerk_rad_s3=round(float(np.sqrt(np.mean(j_out * j_out))), 3),
    )
    return SampledTrajectory(t_grid, q_out, v_out, a_out, j_out, metrics)
