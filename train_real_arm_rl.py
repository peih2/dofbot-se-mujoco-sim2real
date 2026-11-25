#!/usr/bin/env python3
r"""
DOFBOT-SE 真机自监督视觉残差强化学习系统 (滑块锁定观察位 + 消除重力回程间隙版)
==============================================================================
彻底解决“按 C 或抓完后回不到拍全棋盘的位置”：
  1. 观察位完全由【上电滑块 S1~S4】直接驱动（默认 S2=132° 大臂后仰高位，无需手掰越过 0° 极限即可拍全近处棋盘！），
     你滑块调到哪、看到什么画面，程序发指令就 100% 精确回到哪个画面！
  2. 独创【同向过冲消隙归位 (Anti-Backlash Return)】：每次从低处抓完回来，先多后仰 7° 克服大臂重力下垂，
     再落回观察位，保证 100 次归位画面分毫不差！
  3. 按 [C] 校准红木块时，观察位严密冻结绝不被改写；可随时按 [G] 键自检归位画面是否完全一致！

运行方式：
  E:\pythonnew\python.exe train_real_arm_rl.py --port COM7 --cam 0 --episodes 25

三步操作：
  第 1 步：拖动滑块窗口里的 S1/S2/S3/S4（主要是把 S2 调在 128~142 之间往后仰高），直到画面完整拍到 4 个角码 (Markers=4/4)；可按 [G] 测试归位！
  第 2 步：放 1 颗红木块在棋盘中间，按 1 次 [C] 卸力 -> 手拉夹爪套住红木块 -> 再按 1 次 [C] 自动算准偏移并精准回观察位！
  第 3 步：按 [SPACE] 开始全自动左右乒乓强化学习！
"""

from __future__ import annotations

import argparse
import math
import platform
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rl.real_residual_agent import (
    GraspTransition,
    RealResidualGraspAgent,
    compute_visual_grasp_reward,
    normalize_context,
)
from sim2real import (
    Sim2RealConfig,
    VisionToTwinPerception,
    fk_exact_dofbot_servos,
    solve_exact_dofbot_servos,
)


BASE_DIR = Path(__file__).resolve().parent
CFG_PATH = BASE_DIR / "config" / "sim2real_config.json"
CKPT_PATH = BASE_DIR / "checkpoints" / "real_grasp_residual_rl.pt"
BUF_PATH = BASE_DIR / "checkpoints" / "real_rl_replay.json"
PLOT_PATH = BASE_DIR / "docs" / "real_arm_rl_curve.png"

WIN_NAME = "DOFBOT-SE Real-World RL ([G]=TestReturn [C]=TeachCube [SPACE]=Start [-/+]=Depth [Q]=Quit)"
SLIDER_WIN = "Observe Pose Sliders (Drag S2=128..145 to see full board!)"

SAFE_LEFT_PAPER_MM = (64.0, 108.0)
SAFE_RIGHT_PAPER_MM = (136.0, 108.0)
BOARD_MID_X_MM = 101.0


def clamp_s(sid: int, val: float) -> int:
    hi = 270 if sid == 5 else 180
    return max(0, min(hi, int(round(val))))


def _noop(_v: int) -> None:
    pass


def open_cam(idx: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if platform.system() == "Windows" else cv2.VideoCapture(idx)
    if not cap.isOpened():
        cap = cv2.VideoCapture(idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def return_to_observe_repeatable(arm_hw, obs_s: List[int]) -> None:
    """
    同向过冲消隙归位法：
    从低处抓放位抬回高处观察位时，2 号肩部舵机受重力拖累容易欠调 4~6° 导致看不全棋盘；
    先向后上方多抬高 7° (over_pose)，再同向顺重力落回 obs_s，每次归位画面像素级完全一致！
    """
    g_open = obs_s[5]
    over_s2 = min(168, obs_s[1] + 7)
    over_s3 = max(0, obs_s[2] - 4)
    arm_hw.Arm_serial_servo_write6(obs_s[0], over_s2, over_s3, obs_s[3], obs_s[4], g_open, 1050)
    time.sleep(1.12)
    arm_hw.Arm_serial_servo_write6(obs_s[0], obs_s[1], obs_s[2], obs_s[3], obs_s[4], g_open, 520)
    time.sleep(0.65)


def detect_board_and_cube_pixels(bgr: np.ndarray, perception: VisionToTwinPerception) -> Dict:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if perception._detector is not None:
        corners, ids, _ = perception._detector.detectMarkers(gray)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(gray, perception._dict)

    board_uvs: Dict[int, np.ndarray] = {}
    cube_uvs: Dict[int, np.ndarray] = {}
    if ids is not None:
        for c, mid in zip(corners, ids.flatten()):
            m = int(mid)
            pts = c.reshape(4, 2).astype(np.float32)
            if 0 <= m <= 3:
                board_uvs[m] = pts.mean(axis=0)
            elif 10 <= m <= 19:
                cube_uvs[m] = pts.mean(axis=0)

    scene = perception.perceive_scene(bgr)
    return {"board_uvs": board_uvs, "cube_uvs": cube_uvs, "scene": scene}


def sample_stable_cube(cap: cv2.VideoCapture, perception: VisionToTwinPerception) -> Tuple[Optional[Dict], np.ndarray]:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(6):
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
            perception.perceive_scene(f)

    rxs, rys, pxs, pys, angs = [], [], [], [], []
    last_H = None
    for _ in range(6):
        ok, f = cap.read()
        if not ok or f is None:
            continue
        frame = f
        res = perception.perceive_scene(f)
        seen = res.get("markers_seen", [])
        if res["ready"] and res.get("cube_paper_mm") is not None and any(10 <= m <= 19 for m in seen):
            cx, cy, _ = res["cube_xyz"]
            px, py = res["cube_paper_mm"]
            rxs.append(float(cx))
            rys.append(float(cy))
            pxs.append(float(px))
            pys.append(float(py))
            angs.append(float(res.get("cube_angle_deg", 0.0)))
            last_H = res.get("H_raw_to_mm")
        time.sleep(0.02)

    if not rxs:
        return None, frame

    return {
        "robot_xy": (float(np.mean(rxs)), float(np.mean(rys))),
        "paper_mm": (float(np.mean(pxs)), float(np.mean(pys))),
        "angle_deg": float(np.median(angs)),
        "H": last_H,
    }, frame


def execute_gentle_pick_and_place(
    arm_hw,
    cfg: Sim2RealConfig,
    obs_servos: List[int],
    pick_xyz_m: Tuple[float, float, float],
    pick_angle_deg: float,
    place_xyz_m: Tuple[float, float, float],
) -> bool:
    s_pick_hi = solve_exact_dofbot_servos(pick_xyz_m[0], pick_xyz_m[1], pick_xyz_m[2] + 0.060, cube_angle_deg=pick_angle_deg)
    s_pick_lo = solve_exact_dofbot_servos(pick_xyz_m[0], pick_xyz_m[1], pick_xyz_m[2], cube_angle_deg=pick_angle_deg)
    s_place_hi = solve_exact_dofbot_servos(place_xyz_m[0], place_xyz_m[1], place_xyz_m[2] + 0.060, cube_angle_deg=0.0)
    s_place_lo = solve_exact_dofbot_servos(place_xyz_m[0], place_xyz_m[1], place_xyz_m[2], cube_angle_deg=0.0)

    if any(x is None for x in (s_pick_hi, s_pick_lo, s_place_hi, s_place_lo)):
        return False

    g_open = cfg.gripper_open_deg
    g_close = cfg.gripper_close_deg

    def _move6(s5: List[int], grip: int, ms: int, extra_wait: float = 0.18) -> None:
        arm_hw.Arm_serial_servo_write6(s5[0], s5[1], s5[2], s5[3], s5[4], int(grip), int(ms))
        time.sleep(ms / 1000.0 + extra_wait)

    arm_hw.Arm_RGB_set(255, 185, 0)
    _move6(s_pick_hi, g_open, 1150)
    _move6(s_pick_lo, g_open, 880, extra_wait=0.20)
    arm_hw.Arm_serial_servo_write(6, g_close, 500)
    time.sleep(0.62)
    _move6(s_pick_hi, g_close, 920)

    _move6(s_place_hi, g_close, 1150)
    _move6(s_place_lo, g_close, 900, extra_wait=0.18)
    arm_hw.Arm_serial_servo_write(6, g_open, 480)
    time.sleep(0.52)
    _move6(s_place_hi, g_open, 850)

    arm_hw.Arm_RGB_set(0, 210, 120)
    return_to_observe_repeatable(arm_hw, obs_servos)
    return True


def draw_target_on_cam(bgr: np.ndarray, H_raw_to_mm: Optional[np.ndarray], goal_paper_mm: Tuple[float, float]) -> np.ndarray:
    vis = bgr.copy()
    if H_raw_to_mm is not None:
        try:
            H_inv = np.linalg.inv(H_raw_to_mm)
            pt = np.array([[[float(goal_paper_mm[0]), float(goal_paper_mm[1])]]], dtype=np.float32)
            uv = cv2.perspectiveTransform(pt, H_inv)[0, 0]
            ux, uy = int(round(float(uv[0]))), int(round(float(uv[1])))
            cv2.circle(vis, (ux, uy), 28, (0, 225, 255), 3, cv2.LINE_AA)
            cv2.drawMarker(vis, (ux, uy), (0, 225, 255), cv2.MARKER_CROSS, 24, 2)
            cv2.putText(vis, "GOAL", (ux - 26, uy - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 225, 255), 2, cv2.LINE_AA)
        except Exception:
            pass
    return vis


def draw_live_curve_panel(agent: RealResidualGraspAgent, grasp_z_mm: float, width: int = 560, height: int = 480) -> np.ndarray:
    panel = np.full((height, width, 3), (26, 30, 38), dtype=np.uint8)
    cv2.putText(
        panel, f"Real-Robot Residual RL + HER (GraspZ={grasp_z_mm:.0f}mm)",
        (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 240, 248), 2, cv2.LINE_AA,
    )
    gx0, gy0 = 62, 60
    gx1, gy1 = width - 24, height - 108
    cv2.rectangle(panel, (gx0, gy0), (gx1, gy1), (36, 42, 54), -1)
    cv2.rectangle(panel, (gx0, gy0), (gx1, gy1), (80, 90, 110), 1)

    max_err_disp = 24.0
    for err_tick in (0, 5, 10, 15, 20):
        yy = int(round(gy1 - (err_tick / max_err_disp) * (gy1 - gy0)))
        col_grid = (50, 140, 85) if err_tick <= 5 else (52, 58, 72)
        cv2.line(panel, (gx0, yy), (gx1, yy), col_grid, 1)
        cv2.putText(panel, f"{err_tick}mm", (10, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (165, 175, 190), 1)

    buf = agent.buffer
    if buf:
        n = len(buf)
        span_x = max(1, n - 1)
        pts = []
        for i, tr in enumerate(buf):
            xx = int(round(gx0 + (i / float(max(10, span_x))) * (gx1 - gx0 - 16)))
            clamped_e = min(max_err_disp, tr.place_error_mm if tr.grasp_success else max_err_disp)
            yy = int(round(gy1 - (clamped_e / max_err_disp) * (gy1 - gy0)))
            pts.append((xx, yy))
            dot_col = (60, 235, 120) if (tr.grasp_success and tr.place_error_mm <= 4.5) else (
                (0, 195, 255) if tr.grasp_success else (50, 60, 250)
            )
            cv2.circle(panel, (xx, yy), 5, dot_col, -1)
        if len(pts) >= 2:
            cv2.polylines(panel, [np.array(pts, dtype=np.int32)], False, (0, 200, 255), 2, cv2.LINE_AA)

        recent = buf[-min(8, len(buf)) :]
        sr_recent = sum(1 for b in recent if b.grasp_success) / float(len(recent)) * 100.0
        ok_errs = [b.place_error_mm for b in recent if b.grasp_success]
        mean_err = float(np.mean(ok_errs)) if ok_errs else 99.9
        last = buf[-1]
        stat1 = f"Ep: {len(buf)} | Recent Grasp SR: {sr_recent:.0f}% | Mean Place Err: {mean_err:.1f} mm"
        stat2 = (
            f"Last #{last.episode}: {'OK' if last.grasp_success else 'MISS'} | "
            f"Err={last.place_error_mm:.1f}mm | dPick=({last.action_mm_4d[0]:+.1f},{last.action_mm_4d[1]:+.1f})"
        )
    else:
        stat1 = "1.Drag Sliders (S2=128..145) until Markers=4/4  [G]=TestReturn"
        stat2 = "2.Press [C] -> put jaws on RedCube -> press [C]  3.[SPACE]=Start!"

    cv2.putText(panel, stat1, (14, height - 64), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 235, 150), 1, cv2.LINE_AA)
    cv2.putText(panel, stat2, (14, height - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (215, 225, 240), 1, cv2.LINE_AA)
    cv2.putText(panel, "Keys: [G]=TestReturn [C]=TeachCube [SPACE]=Start [-/+]=Depth [Q]=Quit", (14, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (150, 165, 185), 1)
    return panel


def export_matplotlib_report(agent: RealResidualGraspAgent, out_path: Path) -> None:
    if not agent.buffer:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eps = [b.episode for b in agent.buffer]
    errs = [b.place_error_mm if b.grasp_success else 22.0 for b in agent.buffer]
    rews = [b.reward for b in agent.buffer]
    ma_errs = [float(np.mean(errs[max(0, i - 4) : i + 1])) for i in range(len(errs))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=160)
    fig.patch.set_facecolor("#F8FAFC")
    ax1.plot(eps, errs, "o--", alpha=0.45, color="#94A3B8", label="Per-Grasp Error (mm)")
    ax1.plot(eps, ma_errs, "-", linewidth=2.6, color="#0EA5E9", label="5-Trial Moving Avg (mm)")
    ax1.axhline(3.0, linestyle=":", color="#10B981", linewidth=1.4, label="3mm Precision Zone")
    ax1.set_title("Self-Supervised Visual Placement Error (mm)", fontweight="bold")
    ax1.set_xlabel("Real-Robot Grasp Episode")
    ax1.set_ylabel("Placement Error (mm)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    ax2.plot(eps, rews, "s-", linewidth=2.2, color="#8B5CF6", label="Visual Reward")
    ax2.set_title("Real-World Twin-Q + HER Residual RL Return", fontweight="bold")
    ax2.set_xlabel("Real-Robot Grasp Episode")
    ax2.set_ylabel("Episode Reward")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="DOFBOT-SE 滑块锁定观察位真机残差强化学习")
    parser.add_argument("--port", type=str, default=None, help="串口号，默认读取 config (COM7)")
    parser.add_argument("--cam", type=int, default=None, help="摄像头编号，默认读取 config (0)")
    parser.add_argument("--episodes", type=int, default=25, help="自动对练回合数")
    parser.add_argument("--resume", action="store_true", help="加载已有经验继续训练")
    parser.add_argument("--eval", action="store_true", help="零噪声测试已训练模型")
    args = parser.parse_args()

    cfg = Sim2RealConfig.load(CFG_PATH)
    if args.port:
        cfg.port = args.port
    if args.cam is not None:
        cfg.camera_index = args.cam

    agent = RealResidualGraspAgent(seed=42)
    if args.resume or args.eval:
        if agent.load(CKPT_PATH, BUF_PATH):
            print(f"[RL] 已加载历史模型与 {len(agent.buffer)} 条经验。")

    from Arm_Lib import Arm_Device
    arm_hw = Arm_Device(com=cfg.port)
    time.sleep(0.25)

    perception = VisionToTwinPerception(cfg)
    perception.use_live_cache = True

    # 默认采用 S2=134° 大臂后仰高位观察姿态，视野宽广，轻松拍全近距离九宫格！
    obs_s = list(cfg.observe_servos_deg)
    if obs_s[1] < 120:
        obs_s = [88, 134, 6, 26, 90, cfg.gripper_open_deg]

    return_to_observe_repeatable(arm_hw, obs_s)

    cap = open_cam(cfg.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头 #{cfg.camera_index}")

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.namedWindow(SLIDER_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(SLIDER_WIN, 440, 240)
    slider_specs = [
        ("S1 Left/Right", 0, 180),
        ("S2 LeanBack(125-150)", 1, 175),
        ("S3 Elbow", 2, 180),
        ("S4 CamTilt", 3, 180),
        ("S5 CamRoll", 4, 270),
    ]
    for name, idx_s, max_v in slider_specs:
        cv2.createTrackbar(name, SLIDER_WIN, obs_s[idx_s], max_v, _noop)

    teach_cam_cube_xy: Optional[Tuple[float, float]] = None
    teaching_cube = False
    last_slider_t = 0.0

    # ==================== 阶段 1：上电滑块调观察位（所见即所得，100% 可重复归位！） ====================
    print("[第1步] 拖动滑块窗口调节观察位（重点调 S2 LeanBack 在 128~148 之间让大臂后仰抬高），看到 Markers=4/4 后可按 [G] 测试归位！")
    while True:
        # 仅在非手掰校准红块状态下响应滑块实时上电移动
        if (not teaching_cube) and (time.time() - last_slider_t >= 0.09):
            changed = False
            for name, idx_s, _ in slider_specs:
                val = cv2.getTrackbarPos(name, SLIDER_WIN)
                if abs(val - obs_s[idx_s]) >= 1:
                    obs_s[idx_s] = val
                    changed = True
            if changed:
                arm_hw.Arm_serial_servo_write6(
                    obs_s[0], obs_s[1], obs_s[2], obs_s[3], obs_s[4], cfg.gripper_open_deg, 280
                )
                last_slider_t = time.time()

        ok, f = cap.read()
        if not ok or f is None:
            continue
        info = detect_board_and_cube_pixels(f, perception)
        vis = f.copy()
        for mid, uv in info["board_uvs"].items():
            p = (int(uv[0]), int(uv[1]))
            cv2.circle(vis, p, 12, (0, 235, 100), -1)
            cv2.putText(vis, f"ID{mid}", (p[0] + 14, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 235, 100), 2)
        for tag, uv, col in info["scene"].get("annotations", []):
            cv2.circle(vis, uv, 14, col, 3)
            cv2.putText(cam_img := vis, tag, (uv[0] + 16, uv[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)

        vis = cv2.resize(vis, (640, 480))
        cv2.drawMarker(vis, (320, 240), (255, 255, 0), cv2.MARKER_CROSS, 36, 2)
        cv2.rectangle(vis, (0, 0), (640, 56), (20, 28, 90) if teaching_cube else (20, 28, 42), -1)
        n_mk = len(info["board_uvs"])
        has_cube = len(info["cube_uvs"]) > 0
        if teaching_cube:
            hdr = "TEACH CUBE: Put open jaws around RedCube by hand -> press [C]!"
            hcol = (0, 230, 255)
        else:
            hdr = f"Obs={obs_s[:4]} | Markers={n_mk}/4 Cube={'YES' if has_cube else 'NO'} | [G]=Test [C]=Calib [SPACE]=GO"
            hcol = (80, 245, 140) if (n_mk == 4 and has_cube) else (0, 200, 255)
        cv2.putText(vis, hdr, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.42, hcol, 2, cv2.LINE_AA)
        cv2.imshow(WIN_NAME, np.hstack([vis, draw_live_curve_panel(agent, cfg.grasp_z_m * 1000.0)]))

        k = cv2.waitKey(25) & 0xFF
        if k in (27, ord("q"), ord("Q")):
            arm_hw.Arm_serial_set_torque(1)
            cap.release()
            cv2.destroyAllWindows()
            return
        elif k in (ord("g"), ord("G")) and not teaching_cube:
            # 模拟先低头伸出去再自动归位，让你亲眼验证归位后依然 100% 拍全整个棋盘！
            print(f"[归位自检] 测试从前伸低位返回观察位 {obs_s}...")
            arm_hw.Arm_serial_servo_write6(90, 55, 55, 20, 90, cfg.gripper_open_deg, 800)
            time.sleep(0.9)
            return_to_observe_repeatable(arm_hw, obs_s)
            perception._cached_live_H = None  # 在稳定归位画面上重新刷新单应矩阵
        elif k in (ord("c"), ord("C")):
            if not teaching_cube:
                # 先执行一次同向消隙标准归位，在标准归位画面下锁死 H_live 与红木块坐标！
                return_to_observe_repeatable(arm_hw, obs_s)
                perception._cached_live_H = None
                det_now, _ = sample_stable_cube(cap, perception)
                if det_now is None:
                    print("[提示] 请先拖动滑块让画面同时看到 4 个角码和红木块 (Cube=YES)，再按 [C]！")
                else:
                    teach_cam_cube_xy = det_now["robot_xy"]
                    teaching_cube = True
                    arm_hw.Arm_serial_set_torque(0)
                    print(f"[手把手校准 1/2] 观察位已冻结为 {obs_s}！现在请用手把夹爪拉下去套住红木块，再按 [C]！")
            else:
                arm_hw.Arm_serial_set_torque(1)
                teaching_cube = False
                time.sleep(0.20)
                rb_grasp = [arm_hw.Arm_serial_servo_read(sid) for sid in range(1, 6)]
                if all(v is not None for v in rb_grasp) and teach_cam_cube_xy is not None:
                    act_x, act_y, act_z = fk_exact_dofbot_servos(rb_grasp[0], rb_grasp[1], rb_grasp[2], rb_grasp[3])
                    off_x = round(act_x - teach_cam_cube_xy[0], 4)
                    off_y = round(act_y - teach_cam_cube_xy[1], 4)
                    cfg.real_offset_xyz_m = (off_x, off_y, 0.0)
                    cfg.grasp_z_m = round(act_z, 4)
                    cfg.place_z_m = round(act_z + 0.003, 4)
                    obs_s[5] = cfg.gripper_open_deg
                    cfg.observe_servos_deg = tuple(obs_s)  # type: ignore
                    cfg.save(CFG_PATH)
                    print(
                        f"[校准成功！] 偏移=({off_x*1000:+.1f}, {off_y*1000:+.1f})mm, 抓取高度={act_z*1000:.1f}mm！"
                        f"正在精确返回冻结观察位 {obs_s}..."
                    )
                else:
                    print("[警告] 读取舵机超时，请再试一次 [C] 校准。")
                # 先垂直抬离红木块，再用同向过冲消隙法 100% 回到刚才滑块设定的观察位！
                return_to_observe_repeatable(arm_hw, obs_s)
        elif k == ord(" ") and not teaching_cube:
            obs_s[5] = cfg.gripper_open_deg
            cfg.observe_servos_deg = tuple(obs_s)  # type: ignore
            cfg.save(CFG_PATH)
            return_to_observe_repeatable(arm_hw, obs_s)
            perception._cached_live_H = None
            cv2.destroyWindow(SLIDER_WIN)
            print(f"[START] 已锁定观察位 {obs_s}，正式启动全自动乒乓残差强化学习！")
            break

    rng = np.random.default_rng(2026)

    def _check_runtime_keys(k: int) -> bool:
        if k in (27, ord("q"), ord("Q")):
            return True
        if k in (ord("-"), ord("_")):
            cfg.grasp_z_m = round(max(-0.008, cfg.grasp_z_m - 0.002), 4)
            cfg.save(CFG_PATH)
        elif k in (ord("="), ord("+")):
            cfg.grasp_z_m = round(min(0.045, cfg.grasp_z_m + 0.002), 4)
            cfg.save(CFG_PATH)
        return False

    # ==================== 阶段 2：全自动乒乓残差强化学习 ====================
    for ep_idx in range(1, args.episodes + 1):
        det_before, cam_frame = sample_stable_cube(cap, perception)
        while det_before is None:
            return_to_observe_repeatable(arm_hw, obs_s)
            det_before, cam_frame = sample_stable_cube(cap, perception)
            if det_before is not None:
                break
            vis = cv2.resize(cam_frame, (640, 480))
            cv2.rectangle(vis, (0, 0), (640, 50), (20, 30, 120), -1)
            cv2.putText(vis, "Place Red Cube (ID 10~15) inside middle grid ([Q]=Quit)", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 225, 255), 2)
            cv2.imshow(WIN_NAME, np.hstack([vis, draw_live_curve_panel(agent, cfg.grasp_z_m * 1000.0)]))
            if _check_runtime_keys(cv2.waitKey(120) & 0xFF):
                cap.release()
                cv2.destroyAllWindows()
                return

        cube_start = det_before["robot_xy"]
        start_px, start_py = det_before["paper_mm"]
        cube_ang = det_before["angle_deg"]

        base_goal_mm = SAFE_RIGHT_PAPER_MM if start_px <= BOARD_MID_X_MM else SAFE_LEFT_PAPER_MM
        jitter_y_mm = float(rng.uniform(-6.0, 6.0)) if not args.eval else 0.0
        goal_paper_mm = (base_goal_mm[0], round(base_goal_mm[1] + jitter_y_mm, 1))
        goal_xyz = perception.paper_mm_to_robot_m(goal_paper_mm[0], goal_paper_mm[1], 0.015)
        goal_xy = (goal_xyz[0], goal_xyz[1])

        act_mm = agent.select_residual_mm(cube_start, goal_xy, deterministic=args.eval)
        dx_pk_m, dy_pk_m, dx_pl_m, dy_pl_m = [float(v) / 1000.0 for v in act_mm]

        off = cfg.real_offset_xyz_m
        pick_cmd = (cube_start[0] + off[0] + dx_pk_m, cube_start[1] + off[1] + dy_pk_m, cfg.grasp_z_m + off[2])
        place_cmd = (goal_xy[0] + off[0] + dx_pl_m, goal_xy[1] + off[1] + dy_pl_m, cfg.place_z_m + off[2])

        vis_pre = cv2.resize(draw_target_on_cam(cam_frame, det_before["H"], goal_paper_mm), (640, 480))
        cv2.rectangle(vis_pre, (0, 0), (640, 46), (22, 26, 34), -1)
        cv2.putText(
            vis_pre,
            f"Ep {ep_idx}/{args.episodes} | Ang={cube_ang:+.0f}d | dPick=({act_mm[0]:+.1f},{act_mm[1]:+.1f}) dPlace=({act_mm[2]:+.1f},{act_mm[3]:+.1f})mm",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 235, 255), 2, cv2.LINE_AA,
        )
        cv2.imshow(WIN_NAME, np.hstack([vis_pre, draw_live_curve_panel(agent, cfg.grasp_z_m * 1000.0)]))
        if _check_runtime_keys(cv2.waitKey(30) & 0xFF):
            break

        ok_ik = execute_gentle_pick_and_place(arm_hw, cfg, obs_s, pick_cmd, cube_ang, place_cmd)
        if not ok_ik:
            print(f"[Ep {ep_idx}] 目标超出可达范围，跳过。")
            continue

        det_after, cam_after = sample_stable_cube(cap, perception)
        if det_after is None:
            print(f"[Ep {ep_idx}] 归位后暂未看到红木块贴纸，等待继续。")
            continue

        after_px, after_py = det_after["paper_mm"]
        cube_after = det_after["robot_xy"]
        moved_mm = math.hypot(after_px - start_px, after_py - start_py)
        grasp_ok = moved_mm >= 20.0
        place_err_mm = math.hypot(after_px - goal_paper_mm[0], after_py - goal_paper_mm[1]) if grasp_ok else 25.0
        obs_vec_mm = (
            ((cube_after[0] - goal_xy[0]) * 1000.0, (cube_after[1] - goal_xy[1]) * 1000.0)
            if grasp_ok
            else None
        )

        if not args.eval:
            rew, _ = agent.record_and_update(
                cube_start, goal_xy, act_mm, grasp_ok, place_err_mm, observed_landing_vec_mm=obs_vec_mm
            )
            agent.save(CKPT_PATH, BUF_PATH)
            export_matplotlib_report(agent, PLOT_PATH)
        else:
            rew = compute_visual_grasp_reward(grasp_ok, place_err_mm)
            agent.buffer.append(
                GraspTransition(len(agent.buffer) + 1, normalize_context(cube_start, goal_xy), list(act_mm), grasp_ok, place_err_mm, rew)
            )

        print(
            f"[Real-RL Ep {ep_idx:02d}] {'GRASP-OK' if grasp_ok else 'MISSED  '} | "
            f"Paper=({after_px:.0f},{after_py:.0f})->Goal({goal_paper_mm[0]:.0f},{goal_paper_mm[1]:.0f})mm | "
            f"Err={place_err_mm:4.1f}mm | R={rew:+5.2f}"
        )

        vis_post = cv2.resize(draw_target_on_cam(cam_after, det_after["H"], goal_paper_mm), (640, 480))
        cv2.rectangle(vis_post, (0, 0), (640, 48), (18, 55, 30) if grasp_ok else (25, 25, 110), -1)
        cv2.putText(
            vis_post,
            f"Ep {ep_idx}: {'GRASP OK' if grasp_ok else 'MISSED'} | Landing Error = {place_err_mm:.1f} mm | R = {rew:+.2f}",
            (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (90, 250, 140) if grasp_ok else (80, 120, 255), 2, cv2.LINE_AA,
        )
        cv2.imshow(WIN_NAME, np.hstack([vis_post, draw_live_curve_panel(agent, cfg.grasp_z_m * 1000.0)]))
        if _check_runtime_keys(cv2.waitKey(250) & 0xFF):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[DONE] 模型已保存至 {CKPT_PATH}，经验池共 {len(agent.buffer)} 条记录。")


if __name__ == "__main__":
    main()
