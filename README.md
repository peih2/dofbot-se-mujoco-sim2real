# DOFBOT-SE MuJoCo 3D 物理数字孪生与 Sim-to-Real 智能避障操作系统

面向**具身智能 / 机器人运动规划与控制 / 机器视觉算法岗**打造的全栈算法工程项目。为 **Yahboom DOFBOT-SE** 六自由度视觉机械臂从零构建 **1:1 刚体接触动力学模型 (`MJCF`)**，打通 **眼在手上视觉重构 → 自适应阻尼最小二乘雅可比逆解 (`DLS-IK`) → 双向 `RRT-Connect` 避障与五次多项式轨迹优化 / 残差操作空间强化学习 (`Residual OSC-PPO`) → 数字孪生碰撞预审安全网关 → 真机闭环执行** 的完整链路。

---

## System Architecture (系统整体架构)

![DOFBOT-SE MuJoCo 3D Digital Twin & Sim-to-Real Architecture](docs/system_architecture.png)

## 3D Digital Twin & Quantitative Ablation Benchmarks (三维仿真与消融实验)

![MuJoCo 3D Digital Twin RRT-Connect Obstacle Avoidance](docs/digital_twin_rrt_hero.png)

![Kinematics & Motion Planning Quantitative Ablation](docs/benchmark_dashboard.png)

![Residual OSC-PPO Learning Curve](docs/rl_training_curve.png)

## 核心量化指标（实测消融结果）

| 模块维度 | 对比基线 (Baseline) | 本项目方法 (Ours) | 实测提升 / 核心指标 |
| :--- | :--- | :--- | :--- |
| **MJCF 物理孪生对齐** | 理论连杆几何正运动学 | MuJoCo 6-DOF 刚体模型 | 全空间几何对齐误差 **`< 0.05 mm`** |
| **高精度逆运动学** | 1° 整数舵机分辨率受限 (`2.77 mm`) | 自适应阻尼 `DLS Jacobian` + 零空间限位优化 | 末端定位 RMSE **`0.255 mm`**（均值 **`8.0` 次迭代**） |
| **三维空间避障规划** | 关节空间直线插值（碰撞率 `100%`） | 双向 `Bi-RRT-Connect` + `Shortcut` 剪枝 | 跨障规划成功率 **`100.0%`**，平均耗时 **`30.65 ms`**，路径缩短 **`19.6%`** |
| **高阶平滑轨迹生成** | 分段线性插值 (`713.3 rad/s³`) | 保单调 $C^2$ 五次多项式时间参数化 | 峰值角加速度降低 **`83.9%`**，RMS Jerk 抖动降低 **`88.0%`** |
| **强化学习避障控制** | 纯名义吸引 / 关节空间 PPO (`0.0%`) | `Residual OSC-PPO` + 动力学域随机化 | 4 万步快速收敛至 **`66.7%`** 零碰撞绕障成功率（配合安全网关真机 **0 碰撞**） |

---

## 目录结构

```text
dofbot_mujoco_sim2real/
├── assets/
│   └── dofbot_se_scene.xml         # 1:1 尺寸 6-DOF MJCF 动力学模型（含耦合平行夹爪与腕部虚拟相机）
├── sim/
│   └── digital_twin.py             # MuJoCo 数字孪生引擎、Yoshikawa 可操作度与 GJK/EPA 碰撞检测
├── kinematics/
│   └── dls_ik.py                   # 自适应奇异阻尼最小二乘雅可比逆解 + 零空间关节居中梯度投影
├── planning/
│   ├── rrt_connect.py              # 5D 配置空间双向 RRT-Connect 避障与随机捷径剪枝
│   └── trajectory_smoother.py      # 保单调分段五次多项式时间参数化与 Jerk 定量评估
├── rl/
│   └── dofbot_env.py               # Gymnasium 操作空间残差强化学习环境（含 ±20% 阻尼/增益域随机化）
├── sim2real/
│   └── __init__.py                 # 眼在手上场景三维重构 + Sim-Before-Real 碰撞预演安全网关
├── docs/
│   ├── benchmark_summary.json      # 自动化定量消融实验实测指标汇总
│   └── RESUME_AND_INTERVIEW_GUIDE.md # 【可直接粘贴】中英文 STAR 简历模板 + 8 大高频面试深挖解析
├── demo_digital_twin.py            # 双机位 3D 交互数字孪生工作台（免硬件演示全部核心算法）
├── run_sim2real.py                 # 真机硬件在环 Sim-to-Real 视觉避障抓放主控台
├── train_rl_policy.py              # Stable-Baselines3 PPO / SAC 策略训练与收敛曲线导出脚本
├── evaluate_benchmarks.py          # 一键复现全部定量消融实验并导出高清四宫格对比图
└── tests/
    └── test_all.py                 # 全模块自动化单元测试套件
```

---

## 快速启动指南

```powershell
cd E:\项目总和\dofbot_mujoco_sim2real
```

### 1. 启动 3D 双视角数字孪生交互工作台（推荐首先体验！）

```powershell
E:\pythonnew\python.exe demo_digital_twin.py
```
- **`[1]`**：运行 **`DLS-IK` + 双向 `RRT-Connect` 三维绕障 + 五次多项式平滑抓放**（三维空间实时渲染青绿渐变轨迹球！）
- **`[2]`**：运行预训练 **`Residual OSC-PPO` 强化学习神经网络策略**自主绕过圆柱障碍物到达目标
- **`[3]`**：测试 **`Sim-Before-Real` 安全网关拦截**（故意生成低空穿障轨迹，观察数字孪生如何在发往真机前精准阻断报警）
- **`[R]`**：随机重置木块、目标与三维障碍物位置；**`[C]`**：切换第三人称全景 / 侧视 / 俯视机位

### 2. 真机硬件在环 Sim-to-Real 闭环运行

```powershell
# 真机模式（把 COM6 替换为实际串口号）
E:\pythonnew\python.exe run_sim2real.py --port COM6 --cam 1

# 纯孪生预演模式（无需串口硬件）
E:\pythonnew\python.exe run_sim2real.py --sim-only
```

### 3. 一键复现消融评测图表、RL 训练与单元测试

```powershell
# 导出 docs/benchmark_dashboard.png 与 docs/digital_twin_rrt_hero.png
E:\pythonnew\python.exe evaluate_benchmarks.py

# 重新训练或继续长程训练 PPO / SAC 策略 (例如 100,000 步冲击 90%+ 成功率)
E:\pythonnew\python.exe train_rl_policy.py --algo ppo --timesteps 100000

# 运行自动化单元测试
E:\pythonnew\python.exe -m unittest discover -s tests -v
```

> 简历书写模板与面试官高频追问标准答案请直接查阅：[docs/RESUME_AND_INTERVIEW_GUIDE.md](docs/RESUME_AND_INTERVIEW_GUIDE.md)
