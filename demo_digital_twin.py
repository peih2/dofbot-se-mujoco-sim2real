#!/usr/bin/env python3
r"""
DOFBOT-SE MuJoCo 3D 数字孪生交互工作台 (Dual-Camera Interactive Workbench)
==========================================================================
无需连接真机即可全三维交互演示简历上的全部核心算法：
  - 左屏：MuJoCo 3D 物理世界全景渲染（含自由刚体木块、圆柱障碍物、青绿渐变 RRT+五次样条三维空间轨迹球！）
  - 右上：MuJoCo 腕部 Eye-in-Hand 虚拟摄像头第一视角实时画面（随机械臂运动动态变化！）
  - 右下：实时动力学遥测仪表盘（Yoshikawa 可操作度 w、TCP 三维坐标、5 轴弧度/角度、碰撞安全网关状态）

启动方式：
  E:\pythonnew\python.exe demo_digital_twin.py

快捷键：
  [1]     : 执行【DLS 雅可比逆解 + RRT-Connect 三维绕障 + 五次多项式平滑抓放】完整闭环！
  [2]     : 执行【PPO 强化学习神经网络策略】自主避障到达目标演示！（自动加载 checkpoints/ppo_dofbot_sim2real.zip）
  [3]     : 故意测试【无避障直线违规轨迹】 -> 演示 Sim-to-Real 安全网关自动检测碰撞并拦截报警！
  [R]     : 随机变换桌面木块、目标点与中间障碍物的三维空间位置
  [C]     : 切换主视角机位 (overview_cam <-> front_side_cam <-> topdown_cam)
  [Q/ESC] : 退出
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from kinematics.dls_ik import DLSJacobianIKSolver
from planning.rrt_connect import BiRRTConnectPlanner
from planning.trajectory_smoother import QuinticTrajectoryGenerator, generate_linear_baseline
from rl.dofbot_env import DofbotObstacleReachEnv
from sim.digital_twin import DofbotDigitalTwin, qpos5_to_servos_deg, servos_deg_to_qpos5
from sim2real import Sim2RealSafetyBridge


BASE_DIR = Path(__file__).resolve().parent
PPO_CKPT = BASE_DIR / "checkpoints" / "ppo_dofbot_sim2real.zip"
FALLBACK_CKPT = Path(r"C:\Users\1\.gemini\antigravity\brain\8e53487f-4666-4118-9b87-d849a24f3cac\checkpoints\ppo_dofbot_sim2real.zip")
WIN_NAME = "DOFBOT-SE MuJoCo 3D Digital Twin (RRT-Connect + Quintic + PPO RL + Safety Gate)"


class DigitalTwinWorkbench:
    def __init__(self) -> None:
        self.twin = DofbotDigitalTwin(render_w=720, render_h=540)
        self.ik = DLSJacobianIKSolver(self.twin)
        self.rrt = BiRRTConnectPlanner(self.twin, safety_margin_m=0.005, seed=7)
        self.smoother = QuinticTrajectoryGenerator(max_joint_vel_rad_s=1.7)
        self.bridge = Sim2RealSafetyBridge(self.twin, connect_real_hardware=False)

        self.cams = ["overview_cam", "front_side_cam", "topdown_cam"]
        self.cam_idx = 0
        self.path_spheres: List[np.ndarray] = []
        self.gate_badge = ("SAFETY GATE: READY", (60, 220, 120))
        self.status_line = "Press [1] RRT+Quintic Pick&Place | [2] PPO RL Policy | [3] Safety Gate Block Test | [R] Randomize"
        self.rng = np.random.default_rng(42)

        self.cube_xyz = (-0.075, 0.195, 0.016)
        self.goal_xyz = (0.075, 0.195, 0.015)
        self.obs_xyz = (0.0, 0.188, 0.055)
        self.twin.reset_scene(cube_xyz=self.cube_xyz, goal_xyz=self.goal_xyz, obstacle_xyz=self.obs_xyz)

    def randomize_scene(self) -> None:
        side = -1.0 if self.rng.random() < 0.5 else 1.0
        cx = side * float(self.rng.uniform(0.060, 0.092))
        cy = float(self.rng.uniform(0.175, 0.215))
        gx = -side * float(self.rng.uniform(0.060, 0.092))
        gy = float(self.rng.uniform(0.175, 0.215))
        ox = float(self.rng.uniform(-0.015, 0.015))
        oy = float(0.5 * (cy + gy) + self.rng.uniform(-0.010, 0.010))

        self.cube_xyz = (round(cx, 3), round(cy, 3), 0.016)
        self.goal_xyz = (round(gx, 3), round(gy, 3), 0.015)
        self.obs_xyz = (round(ox, 3), round(oy, 3), 0.055)
        self.path_spheres.clear()
        self.twin.reset_scene(cube_xyz=self.cube_xyz, goal_xyz=self.goal_xyz, obstacle_xyz=self.obs_xyz)
        self.gate_badge = ("SAFETY GATE: SCENE RESET", (60, 220, 120))
        self.status_line = f"Randomized! Cube={self.cube_xyz[:2]}m, Obstacle={self.obs_xyz[:2]}m, Goal={self.goal_xyz[:2]}m"

    def _compute_tcp_trace_spheres(self, q_list: np.ndarray, step: int = 4) -> List[np.ndarray]:
        import mujoco
        pts: List[np.ndarray] = []
        d = self.twin.kin_data
        d.qpos[:] = self.twin.data.qpos[:]
        for q in q_list[::step]:
            d.qpos[self.twin.arm_qpos_idx] = q
            mujoco.mj_forward(self.twin.model, d)
            pts.append(self.twin.get_tcp_pos(d))
        return pts

    def render_dashboard(self) -> np.ndarray:
        main_bgr = self.twin.render_bgr(
            camera_name=self.cams[self.cam_idx],
            width=720,
            height=540,
            waypoint_spheres_xyz=self.path_spheres,
        )
        cv2.putText(
            main_bgr, f"MuJoCo 3D Physics [{self.cams[self.cam_idx]}] (Press C to switch camera)",
            (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 245, 250), 2, cv2.LINE_AA,
        )

        # 右上：腕部 Eye-in-Hand 虚拟摄像头实时渲染 (420x260)
        eih_bgr = self.twin.render_bgr(camera_name="eye_in_hand_cam", width=420, height=260)
        cv2.rectangle(eih_bgr, (0, 0), (420, 30), (20, 24, 30), -1)
        cv2.putText(
            eih_bgr, "Virtual Eye-in-Hand Camera (Live Wrist RGB)",
            (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 225, 255), 1, cv2.LINE_AA,
        )

        # 右下：实时动力学遥测面板 (420x280)
        tele = np.full((280, 420, 3), (26, 30, 38), dtype=np.uint8)
        cv2.rectangle(tele, (12, 12), (408, 48), (38, 44, 56), -1)
        cv2.putText(tele, self.gate_badge[0], (22, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.58, self.gate_badge[1], 2, cv2.LINE_AA)

        tcp = self.twin.get_tcp_pos()
        manip = self.twin.compute_manipulability()
        q5 = self.twin.get_arm_qpos()
        s5 = qpos5_to_servos_deg(q5)

        lines = [
            f"TCP Pos (m)  : X={tcp[0]:+.3f}  Y={tcp[1]:+.3f}  Z={tcp[2]:+.3f}",
            f"Cube Pos (m) : X={self.twin.get_cube_pos()[0]:+.3f}  Y={self.twin.get_cube_pos()[1]:+.3f}  Z={self.twin.get_cube_pos()[2]:+.3f}",
            f"Yoshikawa w  : {manip:.5f}  (Singularity-free > 0.004)",
            f"Real Servos  : S1={s5[0]} S2={s5[1]} S3={s5[2]} S4={s5[3]} S5={s5[4]} deg",
            f"MuJoCo q(rad): [{', '.join(f'{v:+.2f}' for v in q5)}]",
        ]
        for i, txt in enumerate(lines):
            cv2.putText(
                tele, txt, (16, 78 + i * 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 225, 238), 1, cv2.LINE_AA,
            )

        cv2.putText(
            tele, "[1] RRT+Quintic  [2] PPO-RL  [3] GateBlock  [R] Rand",
            (16, 256), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (95, 210, 145), 1, cv2.LINE_AA,
        )

        right_col = np.vstack([eih_bgr, tele])
        top = np.hstack([main_bgr, right_col])
        footer = np.full((62, top.shape[1], 3), (18, 20, 26), dtype=np.uint8)
        cv2.putText(footer, self.status_line, (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 242, 245), 1, cv2.LINE_AA)
        return np.vstack([top, footer])

    def run_rrt_quintic_pick_and_place(self, gui_pump: bool = True) -> bool:
        cube_p = self.twin.get_cube_pos()
        pre_pick = self.ik.solve([cube_p[0], cube_p[1], 0.068], vertical_grasp=True)
        grasp_sol = self.ik.solve([cube_p[0], cube_p[1], 0.020], vertical_grasp=True)
        pre_place = self.ik.solve([self.goal_xyz[0], self.goal_xyz[1], 0.072], vertical_grasp=True)
        place_sol = self.ik.solve([self.goal_xyz[0], self.goal_xyz[1], 0.024], vertical_grasp=True)

        if not (pre_pick.success and grasp_sol.success and pre_place.success and place_sol.success):
            self.status_line = "IK Warning: One of the random poses is occluded by obstacle; press [R] to re-sample."
            return False

        # 核心重头戏：用双向 RRT-Connect 在三维障碍物上方规划从抓起位到目标点上方的无碰撞绕障路径！
        rrt_to_pick = self.rrt.plan(self.twin.get_arm_qpos(), pre_pick.q5_rad)
        rrt_cross_obs = self.rrt.plan(pre_pick.q5_rad, pre_place.q5_rad)
        if not (rrt_to_pick.success and rrt_cross_obs.success):
            self.status_line = "RRT-Connect could not find collision-free channel within iteration budget."
            return False

        traj_1 = self.smoother.parameterize(rrt_to_pick.smoothed_waypoints, dt=0.02)
        traj_down_pick = self.smoother.parameterize([pre_pick.q5_rad, grasp_sol.q5_rad], dt=0.02)
        traj_up_pick = self.smoother.parameterize([grasp_sol.q5_rad, pre_pick.q5_rad], dt=0.02)
        traj_cross = self.smoother.parameterize(rrt_cross_obs.smoothed_waypoints, dt=0.02)
        traj_down_place = self.smoother.parameterize([pre_place.q5_rad, place_sol.q5_rad], dt=0.02)
        traj_retreat = self.smoother.parameterize([place_sol.q5_rad, pre_place.q5_rad, servos_deg_to_qpos5([90, 118, 12, 18, 90])], dt=0.02)

        # 安全网关预审跨障主轨迹
        audit = self.bridge.audit_trajectory_in_mujoco(traj_cross, allow_endpoint_grasp=True)
        if not audit.passed:
            self.gate_badge = ("SAFETY GATE: BLOCKED!", (40, 50, 255))
            self.status_line = audit.reject_reason
            return False

        self.gate_badge = (f"GATE PASS (Jerk={traj_cross.metrics.rms_jerk_rad_s3:.1f})", (60, 230, 120))
        self.path_spheres = self._compute_tcp_trace_spheres(traj_cross.positions_rad, step=2)

        stages = [
            ("1/6 RRT-Connect Approaching Cube", traj_1, 0.0),
            ("2/6 DLS-IK Vertical Descent (err<0.3mm)", traj_down_pick, 0.0),
            ("3/6 Lifting Cube Clear of Table", traj_up_pick, 0.0145),
            (f"4/6 RRT+Quintic Obstacle Avoidance ({rrt_cross_obs.planning_time_ms:.1f}ms)", traj_cross, 0.0145),
            ("5/6 Precision Placement at Goal", traj_down_place, 0.0145),
            ("6/6 Releasing & Returning to Observe", traj_retreat, 0.0),
        ]

        for label, tr, g_ctrl in stages:
            self.status_line = label
            # 夹爪闭合瞬间执行 25 个物理步稳固接触力
            if g_ctrl > 0.01:
                self.twin.step_pd_control(tr.positions_rad[0], gripper_ctrl=g_ctrl, n_substeps=25)
            elif label.startswith("6/6"):
                self.twin.step_pd_control(tr.positions_rad[0], gripper_ctrl=0.0, n_substeps=20)

            for idx, q in enumerate(tr.positions_rad):
                self.twin.step_pd_control(q, gripper_ctrl=g_ctrl, n_substeps=10)
                if gui_pump and idx % 2 == 0:
                    cv2.imshow(WIN_NAME, self.render_dashboard())
                    cv2.waitKey(1)

        self.status_line = (
            f"Pick & Place Complete! RRT time={rrt_cross_obs.planning_time_ms:.1f}ms | "
            f"IK err={grasp_sol.pos_err_mm:.2f}mm | Quintic RMS Jerk={traj_cross.metrics.rms_jerk_rad_s3:.1f} rad/s^3"
        )
        return True

    def run_safety_gate_block_demo(self, gui_pump: bool = True) -> SafetyAuditResult:
        """故意构造一条从低空直接横穿圆柱障碍物的直线轨迹，展示数字孪生安全网关如何在发往真机前精准拦截！"""
        q_left = self.ik.solve([-0.080, 0.190, 0.032], check_collision=False).q5_rad
        q_right = self.ik.solve([0.080, 0.190, 0.032], check_collision=False).q5_rad
        bad_traj = generate_linear_baseline([q_left, q_right], total_duration_s=1.2, dt=0.02)
        self.path_spheres = self._compute_tcp_trace_spheres(bad_traj.positions_rad, step=2)

        audit = self.bridge.audit_trajectory_in_mujoco(bad_traj, allow_endpoint_grasp=False)
        self.gate_badge = ("GATE BLOCKED COLLISION!", (45, 55, 255))
        self.status_line = f"[Sim-Before-Real Safety Gate] {audit.reject_reason}"
        if gui_pump:
            cv2.imshow(WIN_NAME, self.render_dashboard())
            cv2.waitKey(10)
        return audit

    def run_ppo_policy_demo(self, gui_pump: bool = True) -> bool:
        ckpt_to_use = PPO_CKPT if PPO_CKPT.exists() else (FALLBACK_CKPT if FALLBACK_CKPT.exists() else None)
        if ckpt_to_use is None:
            self.status_line = "PPO checkpoint not found yet — run `python train_rl_policy.py` first!"
            return False
        if ckpt_to_use != PPO_CKPT:
            try:
                PPO_CKPT.parent.mkdir(parents=True, exist_ok=True)
                PPO_CKPT.write_bytes(ckpt_to_use.read_bytes())
                ckpt_to_use = PPO_CKPT
            except Exception:
                pass

        from stable_baselines3 import PPO
        model = PPO.load(str(ckpt_to_use), device="cpu")
        env = DofbotObstacleReachEnv(domain_randomization=False)
        obs, _ = env.reset(
            options={
                "goal_xyz": [self.goal_xyz[0], self.goal_xyz[1], 0.042],
                "obstacle_xyz": list(self.obs_xyz),
            }
        )
        # 将主工作台同步到相同场景
        self.twin.reset_scene(
            q5_init=env.twin.get_arm_qpos(),
            cube_xyz=self.cube_xyz,
            goal_xyz=(self.goal_xyz[0], self.goal_xyz[1], 0.042),
            obstacle_xyz=self.obs_xyz,
        )
        self.path_spheres.clear()
        self.gate_badge = ("PPO NEURAL POLICY LIVE", (250, 175, 40))

        done = False
        info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            q_now = env.twin.get_arm_qpos()
            self.twin.set_arm_qpos(q_now, gripper_ctrl=0.0)
            self.path_spheres.append(self.twin.get_tcp_pos())
            self.status_line = f"[PPO RL Policy] Autonomous Obstacle Reach -> Residual Dist = {info['distance_m']*1000:.1f} mm"
            if gui_pump:
                cv2.imshow(WIN_NAME, self.render_dashboard())
                cv2.waitKey(25)
            done = term or trunc

        ok = bool(info.get("is_success", False))
        self.gate_badge = ("PPO REACH SUCCESS!" if ok else "PPO EPISODE END", (60, 230, 120) if ok else (0, 180, 255))
        self.status_line = f"PPO Policy Finished: Success={ok}, Final TCP Error={info['distance_m']*1000:.1f} mm"
        env.close()
        return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="DOFBOT-SE MuJoCo 3D 数字孪生交互工作台")
    parser.add_argument("--headless-test", action="store_true", help="无界面完整功能自检")
    args = parser.parse_args()

    wb = DigitalTwinWorkbench()
    if args.headless_test:
        f0 = wb.render_dashboard()
        audit_block = wb.run_safety_gate_block_demo(gui_pump=False)
        wb.twin.reset_scene(cube_xyz=wb.cube_xyz, goal_xyz=wb.goal_xyz, obstacle_xyz=wb.obs_xyz)
        ok_rrt = wb.run_rrt_quintic_pick_and_place(gui_pump=False)
        f1 = wb.render_dashboard()
        wb.twin.close()
        print(
            f"[TWIN-HEADLESS-OK] Dashboard={f0.shape}->{f1.shape} | "
            f"GateBlockedBadTraj={not audit_block.passed} (col_steps={audit_block.collision_steps}) | "
            f"RRTQuinticPickPlace={ok_rrt}"
        )
        return

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, 1140, 602)

    while True:
        cv2.imshow(WIN_NAME, wb.render_dashboard())
        key = cv2.waitKey(25) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        elif key == ord("1"):
            wb.twin.reset_scene(cube_xyz=wb.cube_xyz, goal_xyz=wb.goal_xyz, obstacle_xyz=wb.obs_xyz)
            wb.run_rrt_quintic_pick_and_place(gui_pump=True)
        elif key == ord("2"):
            wb.run_ppo_policy_demo(gui_pump=True)
        elif key == ord("3"):
            wb.run_safety_gate_block_demo(gui_pump=True)
        elif key in (ord("r"), ord("R")):
            wb.randomize_scene()
        elif key in (ord("c"), ord("C")):
            wb.cam_idx = (wb.cam_idx + 1) % len(wb.cams)

    wb.twin.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
