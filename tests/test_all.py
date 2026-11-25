from __future__ import annotations

import math
import unittest

import numpy as np

from kinematics.dls_ik import DLSJacobianIKSolver
from planning.rrt_connect import BiRRTConnectPlanner
from planning.trajectory_smoother import QuinticTrajectoryGenerator, generate_linear_baseline
from rl.dofbot_env import DofbotObstacleReachEnv
from sim.digital_twin import DofbotDigitalTwin, qpos5_to_servos_deg, servos_deg_to_qpos5
from sim2real import Sim2RealSafetyBridge


class TestDofbotMujocoSim2Real(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.twin = DofbotDigitalTwin(render_w=320, render_h=240)
        cls.ik = DLSJacobianIKSolver(cls.twin)
        cls.rrt = BiRRTConnectPlanner(cls.twin, safety_margin_m=0.008, seed=123)
        cls.smoother = QuinticTrajectoryGenerator(max_joint_vel_rad_s=1.65)
        cls.bridge = Sim2RealSafetyBridge(cls.twin, connect_real_hardware=False)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.twin.close()

    def test_mjcf_matches_analytical_fk_sub_tenth_mm(self) -> None:
        """验证 MJCF 三维骨架与真实 DOFBOT-SE 几何正运动学误差小于 0.05 mm。"""
        for s_pose in ([90, 90, 90, 90, 90], [65, 115, 25, 30, 90], [120, 75, 45, 50, 90]):
            q5 = servos_deg_to_qpos5(s_pose)
            self.twin.set_arm_qpos(q5)
            mj_xyz = self.twin.get_tcp_pos()

            t2, t3, t4 = [math.radians(90.0 - s) for s in s_pose[1:4]]
            r = 0.08285 * math.sin(t2) + 0.08285 * math.sin(t2 + t3) + 0.1600 * math.sin(t2 + t3 + t4)
            z = 0.1050 + 0.08285 * math.cos(t2) + 0.08285 * math.cos(t2 + t3) + 0.1600 * math.cos(t2 + t3 + t4)
            yaw = math.radians(s_pose[0] - 90.0)
            an_xyz = np.array([-r * math.sin(yaw), r * math.cos(yaw), z])

            err_mm = float(np.linalg.norm(mj_xyz - an_xyz)) * 1000.0
            self.assertLess(err_mm, 0.05)
            self.assertEqual(qpos5_to_servos_deg(q5), list(s_pose))

    def test_dls_jacobian_ik_submillimeter_accuracy(self) -> None:
        self.twin.reset_scene()
        sol = self.ik.solve([-0.072, 0.195, 0.035], wrist_yaw_rad=0.25, vertical_grasp=True)
        self.assertTrue(sol.success)
        self.assertLess(sol.pos_err_mm, 0.5)
        self.assertTrue(sol.collision_free)

    def test_rrt_connect_avoids_obstacle_and_quintic_reduces_jerk(self) -> None:
        self.twin.reset_scene(obstacle_xyz=(0.0, 0.190, 0.055))
        q_a = self.ik.solve([-0.080, 0.190, 0.035], check_collision=False).q5_rad
        q_b = self.ik.solve([0.080, 0.190, 0.035], check_collision=False).q5_rad

        plan = self.rrt.plan(q_a, q_b)
        self.assertTrue(plan.direct_line_collided)
        self.assertTrue(plan.success)
        self.assertLessEqual(plan.smoothed_path_length_rad, plan.raw_path_length_rad + 1e-4)

        tr_q = self.smoother.parameterize(plan.smoothed_waypoints, dt=0.005)
        tr_l = generate_linear_baseline(plan.smoothed_waypoints, tr_q.metrics.total_duration_s, dt=0.005)
        self.assertLess(tr_q.metrics.rms_jerk_rad_s3, tr_l.metrics.rms_jerk_rad_s3 * 0.5)

        # 验证安全网关放行避障轨迹，而拦截直接碰撞轨迹
        audit_ok = self.bridge.audit_trajectory_in_mujoco(tr_q)
        self.assertTrue(audit_ok.passed)
        bad_tr = generate_linear_baseline([q_a, q_b], 1.2, dt=0.02)
        audit_bad = self.bridge.audit_trajectory_in_mujoco(bad_tr, allow_endpoint_grasp=False)
        self.assertFalse(audit_bad.passed)

    def test_gymnasium_rl_env_step_and_render(self) -> None:
        env = DofbotObstacleReachEnv(render_mode="rgb_array", domain_randomization=True)
        obs, info = env.reset(seed=7)
        self.assertEqual(obs.shape, (22,))
        obs2, rew, term, trunc, info2 = env.step(env.action_space.sample())
        self.assertEqual(obs2.shape, (22,))
        self.assertIsInstance(rew, float)
        rgb = env.render()
        self.assertEqual(rgb.shape, (480, 640, 3))
        env.close()


if __name__ == "__main__":
    unittest.main()
