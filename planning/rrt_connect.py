"""
双向快速扩展随机树规划器 (Bi-Directional RRT-Connect + Shortcut 路径剪枝)
========================================================================
参考文献：Kuffner & LaValle, "RRT-Connect: An Efficient Approach to Single-Query Path Planning", ICRA 2000.

核心算法流程：
  1. 在 5 维关节配置空间 C-Space 中同时维护起点树 T_a 与终点树 T_b；
  2. 每轮采样 q_rand（含偏置采样），T_a 向 q_rand 扩展一步得到 q_new 后，
     T_b 立即向 q_new 执行贪心连续 Connect 直至相遇或受阻，随后交换两棵树；
  3. 每条树边采用细粒度线性插值调用 MuJoCo 窄相几何检测器 (含安全膨胀裕度 safety_margin_m)；
  4. 找到可行路径后执行随机捷径剪枝 (Shortcut Pruning)，大幅消除冗余折返并缩短关节行程。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from sim.digital_twin import DofbotDigitalTwin, Q_MAX, Q_MIN


@dataclass
class _TreeNode:
    q: np.ndarray
    parent: Optional[int]


@dataclass
class RRTPlanResult:
    success: bool
    raw_waypoints: List[np.ndarray]
    smoothed_waypoints: List[np.ndarray]
    nodes_explored: int
    planning_time_ms: float
    raw_path_length_rad: float
    smoothed_path_length_rad: float
    direct_line_collided: bool


def compute_cspace_path_length(waypoints: Sequence[np.ndarray]) -> float:
    if len(waypoints) < 2:
        return 0.0
    return float(sum(np.linalg.norm(waypoints[i + 1] - waypoints[i]) for i in range(len(waypoints) - 1)))


class BiRRTConnectPlanner:
    def __init__(
        self,
        twin: DofbotDigitalTwin,
        step_size_rad: float = 0.14,
        edge_resolution_rad: float = 0.04,
        safety_margin_m: float = 0.005,
        max_iterations: int = 1200,
        shortcut_iters: int = 70,
        seed: Optional[int] = None,
    ) -> None:
        self.twin = twin
        self.step_size = step_size_rad
        self.edge_res = edge_resolution_rad
        self.safety_margin = safety_margin_m
        self.max_iters = max_iterations
        self.shortcut_iters = shortcut_iters
        self.rng = np.random.default_rng(seed)

    def is_state_valid(self, q: np.ndarray, allow_endpoint_grasp: bool = False) -> bool:
        if np.any(q < Q_MIN - 1e-5) or np.any(q > Q_MAX + 1e-5):
            return False
        rep = self.twin.check_state_collision(
            q, allow_cube_grasp=allow_endpoint_grasp, safety_margin_m=self.safety_margin
        )
        return not rep.has_collision

    def is_edge_valid(
        self,
        q_from: np.ndarray,
        q_to: np.ndarray,
        allow_endpoints_grasp: bool = True,
    ) -> bool:
        dist = float(np.linalg.norm(q_to - q_from))
        n_steps = max(2, int(math.ceil(dist / self.edge_res)))
        for i in range(n_steps + 1):
            alpha = i / float(n_steps)
            q_mid = q_from + alpha * (q_to - q_from)
            is_end = (i == 0 or i == n_steps) and allow_endpoints_grasp
            margin = 0.0 if is_end else self.safety_margin
            rep = self.twin.check_state_collision(q_mid, allow_cube_grasp=is_end, safety_margin_m=margin)
            if rep.has_collision:
                return False
        return True

    def _nearest_index(self, tree: List[_TreeNode], q_target: np.ndarray) -> int:
        pts = np.array([n.q for n in tree], dtype=np.float64)
        dists = np.linalg.norm(pts - q_target, axis=1)
        return int(np.argmin(dists))

    def _extend(self, tree: List[_TreeNode], q_target: np.ndarray) -> Tuple[str, Optional[int]]:
        near_idx = self._nearest_index(tree, q_target)
        q_near = tree[near_idx].q
        diff = q_target - q_near
        dist = float(np.linalg.norm(diff))

        if dist <= self.step_size:
            q_new = q_target.copy()
            reached = True
        else:
            q_new = q_near + (diff / dist) * self.step_size
            reached = False

        if not self.is_state_valid(q_new, allow_endpoint_grasp=reached) or not self.is_edge_valid(q_near, q_new):
            return "trapped", None

        tree.append(_TreeNode(q=q_new, parent=near_idx))
        new_idx = len(tree) - 1
        return ("reached" if reached else "advanced"), new_idx

    def _connect(self, tree: List[_TreeNode], q_target: np.ndarray) -> Tuple[str, Optional[int]]:
        last_idx: Optional[int] = None
        while True:
            status, idx = self._extend(tree, q_target)
            if idx is not None:
                last_idx = idx
            if status != "advanced":
                return status, last_idx

    @staticmethod
    def _extract_chain(tree: List[_TreeNode], leaf_idx: int) -> List[np.ndarray]:
        chain: List[np.ndarray] = []
        cur: Optional[int] = leaf_idx
        while cur is not None:
            chain.append(tree[cur].q.copy())
            cur = tree[cur].parent
        chain.reverse()
        return chain

    def shortcut_prune(self, path: List[np.ndarray]) -> List[np.ndarray]:
        """随机捷径剪枝 + 二分细分平滑，在不引入任何碰撞的前提下缩短关节空间路径。"""
        if len(path) <= 2:
            return [p.copy() for p in path]

        pruned = [p.copy() for p in path]
        for _ in range(self.shortcut_iters):
            if len(pruned) <= 2:
                break
            i = int(self.rng.integers(0, len(pruned) - 1))
            j = int(self.rng.integers(i + 1, len(pruned)))
            if j <= i + 1:
                continue
            if self.is_edge_valid(pruned[i], pruned[j]):
                pruned = pruned[: i + 1] + pruned[j:]

        return pruned

    def plan(self, q_start: Sequence[float], q_goal: Sequence[float]) -> RRTPlanResult:
        t0 = time.perf_counter()
        qs = np.clip(np.asarray(q_start, dtype=np.float64), Q_MIN, Q_MAX)
        qg = np.clip(np.asarray(q_goal, dtype=np.float64), Q_MIN, Q_MAX)

        # 首先检查直线段是否直接无碰撞通过
        direct_ok = self.is_edge_valid(qs, qg, allow_endpoints_grasp=True)
        if direct_ok:
            raw = [qs.copy(), qg.copy()]
            smooth = self.shortcut_prune(raw)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            plen = compute_cspace_path_length(raw)
            return RRTPlanResult(
                success=True,
                raw_waypoints=raw,
                smoothed_waypoints=smooth,
                nodes_explored=2,
                planning_time_ms=round(dt_ms, 2),
                raw_path_length_rad=round(plen, 4),
                smoothed_path_length_rad=round(compute_cspace_path_length(smooth), 4),
                direct_line_collided=False,
            )

        tree_a: List[_TreeNode] = [_TreeNode(q=qs, parent=None)]
        tree_b: List[_TreeNode] = [_TreeNode(q=qg, parent=None)]
        a_is_start = True

        for it in range(self.max_iters):
            # 15% 概率采样高位安全区偏向（加快机械臂越过桌面障碍物上方通道）
            if self.rng.random() < 0.18:
                q_rand = self.rng.uniform(
                    low=np.array([-1.2, -0.35, 0.05, 0.05, -1.2]),
                    high=np.array([1.2, 0.65, 1.15, 1.15, 1.2]),
                )
            else:
                q_rand = self.rng.uniform(Q_MIN, Q_MAX)

            status_a, idx_a = self._extend(tree_a, q_rand)
            if status_a != "trapped" and idx_a is not None:
                q_new = tree_a[idx_a].q
                status_b, idx_b = self._connect(tree_b, q_new)
                if status_b == "reached" and idx_b is not None:
                    chain_a = self._extract_chain(tree_a, idx_a)
                    chain_b = self._extract_chain(tree_b, idx_b)
                    chain_b.reverse()
                    if a_is_start:
                        raw_path = chain_a + chain_b[1:]
                    else:
                        chain_b_rev = list(reversed(chain_b))
                        chain_a_rev = list(reversed(chain_a))
                        raw_path = chain_b_rev + chain_a_rev[1:]

                    smooth_path = self.shortcut_prune(raw_path)
                    # 安全兜底：若细化后某段极近擦边，退回剪枝前路径
                    valid_smooth = all(
                        self.is_edge_valid(smooth_path[k], smooth_path[k + 1]) for k in range(len(smooth_path) - 1)
                    )
                    if not valid_smooth:
                        smooth_path = raw_path

                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    return RRTPlanResult(
                        success=True,
                        raw_waypoints=raw_path,
                        smoothed_waypoints=smooth_path,
                        nodes_explored=len(tree_a) + len(tree_b),
                        planning_time_ms=round(dt_ms, 2),
                        raw_path_length_rad=round(compute_cspace_path_length(raw_path), 4),
                        smoothed_path_length_rad=round(compute_cspace_path_length(smooth_path), 4),
                        direct_line_collided=True,
                    )

            tree_a, tree_b = tree_b, tree_a
            a_is_start = not a_is_start

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return RRTPlanResult(
            success=False,
            raw_waypoints=[],
            smoothed_waypoints=[],
            nodes_explored=len(tree_a) + len(tree_b),
            planning_time_ms=round(dt_ms, 2),
            raw_path_length_rad=0.0,
            smoothed_path_length_rad=0.0,
            direct_line_collided=True,
        )
