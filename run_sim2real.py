#!/usr/bin/env python3
r"""
DOFBOT-SE 硬件在环 Sim-to-Real 视觉避障抓放主程序
=================================================
完整工作流：
  1. 连接真实 DOFBOT-SE (或 --sim-only 纯数字孪生) 并回到俯拍观察位；
  2. 真实 USB 摄像头识别桌面上的目标木块 (ID 10~19) 与障碍物 (ID 20~49)，
     将真实三维坐标同步映射到 MuJoCo 数字孪生世界；
  3. 在 MuJoCo 中执行 DLS 雅可比逆解 + 双向 RRT-Connect 避障规划 + 五次多项式时间参数化；
  4. 通过 Sim2RealSafetyBridge 执行物理碰撞预演，确认 0 碰撞后向真机串口同步下发轨迹并回读舵机跟踪误差！

运行方式：
  # 真机闭环运行（把 COM6 替换为实际串口号）
  E:\pythonnew\python.exe run_sim2real.py --port COM6 --cam 1

  # 无硬件仅用虚拟相机跑通完整 Sim-to-Real 网关流水线
  E:\pythonnew\python.exe run_sim2real.py --sim-only
"""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

import cv2
import numpy as np

from kinematics.dls_ik import DLSJacobianIKSolver
from planning.rrt_connect import BiRRTConnectPlanner
from planning.trajectory_smoother import QuinticTrajectoryGenerator
from sim.digital_twin import DofbotDigitalTwin, qpos5_to_servos_deg, servos_deg_to_qpos5
from sim2real import Sim2RealConfig, Sim2RealSafetyBridge, VisionToTwinPerception


BASE_DIR = Path(__file__).resolve().parent
CFG_PATH = BASE_DIR / "config" / "sim2real_config.json"
WIN_NAME = "DOFBOT-SE Hardware-in-the-Loop Sim-to-Real Console ([SPACE]=Execute [Q]=Quit)"


def open_cam(idx: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if platform.system() == "Windows" else cv2.VideoCapture(idx)
    if not cap.isOpened():
        cap = cv2.VideoCapture(idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def main() -> None:
    parser = argparse.ArgumentParser(description="DOFBOT-SE Sim-to-Real 视觉避障安全抓放主控")
    parser.add_argument("--port", type=str, default=None, help="真机串口号，如 COM5 / COM6")
    parser.add_argument("--cam", type=int, default=None, help="USB 摄像头编号")
    parser.add_argument("--sim-only", action="store_true", help="不连接串口与物理相机，使用孪生环境演示全链路")
    args = parser.parse_args()

    cfg = Sim2RealConfig.load(CFG_PATH)
    if args.port:
        cfg.port = args.port
    if args.cam is not None:
        cfg.camera_index = args.cam

    twin = DofbotDigitalTwin(render_w=640, render_h=480)
    ik = DLSJacobianIKSolver(twin)
    rrt = BiRRTConnectPlanner(twin, safety_margin_m=0.005)
    smoother = QuinticTrajectoryGenerator(max_joint_vel_rad_s=1.6)
    perception = VisionToTwinPerception(cfg)
    bridge = Sim2RealSafetyBridge(twin, cfg=cfg, connect_real_hardware=(not args.sim_only))

    q_obs = servos_deg_to_qpos5(cfg.observe_servos_deg[:5])
    twin.set_arm_qpos(q_obs)
    if bridge.arm_hw is not None:
        obs_s = cfg.observe_servos_deg
        bridge.arm_hw.Arm_serial_servo_write6(obs_s[0], obs_s[1], obs_s[2], obs_s[3], obs_s[4], obs_s[5], 950)

    cap = None if args.sim_only else open_cam(cfg.camera_index)
    status = "Scene Synced! Press [SPACE] to pre-verify in MuJoCo & execute on DOFBOT-SE."

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    while True:
        if cap is not None and cap.isOpened():
            ok, cam_bgr = cap.read()
            if not ok:
                continue
            scene_info = perception.perceive_scene(cam_bgr)
            if scene_info["ready"]:
                twin.set_cube_pose(scene_info["cube_xyz"])
                twin.set_goal_marker(scene_info["goal_xyz"])
                twin.set_obstacle_pos(scene_info["obstacle_xyz"])
            for tag, uv, col in scene_info.get("annotations", []):
                cv2.circle(cam_bgr, uv, 14, col, 3)
                cv2.putText(cam_bgr, tag, (uv[0] + 16, uv[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA)
            cam_disp = cv2.resize(cam_bgr, (640, 480))
        else:
            cam_disp = twin.render_bgr("eye_in_hand_cam", 640, 480)
            scene_info = {
                "ready": True,
                "cube_xyz": tuple(twin.get_cube_pos().tolist()),
                "goal_xyz": (0.075, 0.195, 0.015),
                "obstacle_xyz": tuple(twin.get_obstacle_pos().tolist()),
            }

        sim_disp = twin.render_bgr("overview_cam", 640, 480)
        cv2.putText(cam_disp, "Eye-in-Hand RGB Input", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 230, 255), 2)
        cv2.putText(sim_disp, "MuJoCo Digital Twin Pre-Verification", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 235, 130), 2)

        top = np.hstack([cam_disp, sim_disp])
        bar = np.full((64, top.shape[1], 3), (20, 23, 30), dtype=np.uint8)
        cv2.putText(bar, status, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 245), 1, cv2.LINE_AA)
        cv2.imshow(WIN_NAME, np.vstack([top, bar]))

        key = cv2.waitKey(25) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        elif key == ord(" ") and scene_info["ready"]:
            cx, cy, _ = scene_info["cube_xyz"]
            gx, gy, _ = scene_info["goal_xyz"]
            ox, oy, _ = scene_info["obstacle_xyz"]
            # 真机执行时叠加安装标定偏移量（下探加深 6mm 抓牢木块中段）
            off = cfg.real_offset_xyz_m if not args.sim_only else (0.0, 0.0, 0.0)
            p_pick_hi = ik.solve([cx + off[0], cy + off[1], 0.072 + off[2]])
            p_pick_lo = ik.solve([cx + off[0], cy + off[1], 0.014 + off[2]])
            p_goal_hi = ik.solve([gx + off[0], gy + off[1], 0.075 + off[2]])
            p_goal_lo = ik.solve([gx + off[0], gy + off[1], 0.019 + off[2]])

            twin.set_obstacle_pos([ox + off[0], oy + off[1], 0.055])
            plan_cross = rrt.plan(p_pick_hi.q5_rad, p_goal_hi.q5_rad)
            if not plan_cross.success:
                status = "Blocked: RRT-Connect found no safe path around obstacle!"
                continue

            segments = [
                (smoother.parameterize(rrt.plan(twin.get_arm_qpos(), p_pick_hi.q5_rad).smoothed_waypoints), cfg.gripper_open_deg, None),
                (smoother.parameterize([p_pick_hi.q5_rad, p_pick_lo.q5_rad]), cfg.gripper_open_deg, (p_pick_lo.q5_rad, cfg.gripper_close_deg, 0.50)),
                (smoother.parameterize([p_pick_lo.q5_rad, p_pick_hi.q5_rad]), cfg.gripper_close_deg, None),
                (smoother.parameterize(plan_cross.smoothed_waypoints), cfg.gripper_close_deg, None),
                (smoother.parameterize([p_goal_hi.q5_rad, p_goal_lo.q5_rad]), cfg.gripper_close_deg, (p_goal_lo.q5_rad, cfg.gripper_open_deg, 0.40)),
                (smoother.parameterize([p_goal_lo.q5_rad, p_goal_hi.q5_rad, q_obs]), cfg.gripper_open_deg, None),
            ]

            aborted = False
            last_rb = None
            for tr, g_deg, dwell_grip in segments:
                audit, rb = bridge.execute_verified_trajectory(tr, gripper_deg=g_deg)
                if not audit.passed:
                    status = f"ABORTED BY DIGITAL TWIN: {audit.reject_reason}"
                    aborted = True
                    break
                if dwell_grip is not None:
                    bridge.actuate_gripper_in_place(dwell_grip[0], dwell_grip[1], dwell_s=dwell_grip[2])
                if rb is not None:
                    last_rb = rb

            if not aborted:
                if last_rb is not None:
                    cmd_s = qpos5_to_servos_deg(q_obs)
                    err_deg = max(abs(a - b) for a, b in zip(cmd_s, last_rb))
                    status = f"Sim-to-Real Execution Verified! Max Servo Readback Error = {err_deg} deg"
                else:
                    status = f"Sim-to-Real Pipeline Verified! RRT={plan_cross.planning_time_ms:.1f}ms, 0 Collisions."

    if cap is not None:
        cap.release()
    twin.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
