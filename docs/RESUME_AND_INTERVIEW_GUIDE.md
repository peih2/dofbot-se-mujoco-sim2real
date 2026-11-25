# 简历项目经历模板（STAR 法则）与高频面试深挖宝典

本文档提炼自 `dofbot_mujoco_sim2real` 实测代码与消融实验数据，所有数字均可通过 `evaluate_benchmarks.py` 与 `train_rl_policy.py` 现场复现，完全经得起算法/工程面试官逐行追问代码细节。

---

## 一、可直接写进简历的项目描述（按岗位方向任选一版）

### 版本 A：具身智能 / 机器人运动规划与控制算法岗（强烈推荐）

**项目名称**：基于 MuJoCo 数字孪生与 Sim-to-Real 的六自由度机械臂避障操作与强化学习系统  
**技术栈**：Python, MuJoCo (MJCF), PyTorch, Stable-Baselines3 (PPO/SAC), OpenCV (ArUco/Homography), SciPy, 串口总线驱动

- **数字孪生建模与高精度逆运动学**：为 6-DOF 视觉机械臂构建 1:1 刚体接触动力学 `MJCF` 模型与腕部 `Eye-in-Hand` 虚拟渲染相机（全空间正运动学几何对齐误差 `< 0.05 mm`）；设计基于 Yoshikawa 可操作度指标的**自适应奇异阻尼最小二乘雅可比逆解器（DLS-IK）与零空间关节限位梯度投影**，在 60 组随机位姿上实现 **`0.255 mm` 定位 RMSE**（平均 8.0 次迭代收敛）。
- **三维避障运动规划与高阶平滑控制**：针对桌面三维障碍物遮挡场景，实现 5 维配置空间**双向 RRT-Connect 规划与随机捷径剪枝（Shortcut Pruning）**，规划成功率达 **`100%`**、平均耗时 **`30.6 ms`** 并缩短 **`19.6%`** 关节行程；提出保单调速度分配的 **$C^2$ 连续分段五次多项式时间参数化**方法，相比分段线性插值将峰值角加速度降低 **`83.9%`**、均方根加加速度（RMS Jerk）降低 **`88.0%`**，显著抑制真机舵机冲击抖振。
- **操作空间残差强化学习与 Sim-to-Real 安全闭环**：结合 **操作空间雅可比控制（OSC）与残差强化学习（Residual RL）** 架构，引入关节阻尼（`±20%`）与伺服增益（`±15%`）动力学域随机化训练 PPO 避障策略，解决纯关节空间 RL 探索效率低下问题；设计 **Sim-Before-Real 物理碰撞预审安全网关**，下发串口前在 MuJoCo 窄相碰撞引擎中完成全轨迹预演与速度包络校验，实现真机端零碰撞安全部署。

---

### 版本 B：英文简历版 (For Foreign Enterprises / Research Internships)

**Six-DOF Robotic Arm Digital Twin, Motion Planning & Sim-to-Real Manipulation System** | *MuJoCo, PyTorch, SB3, OpenCV*
- **Physics-Accurate Digital Twin & DLS-IK**: Authored a 1:1 6-DOF `MJCF` rigid-body dynamics model with a coupled parallel gripper and virtual eye-in-hand RGB camera (`< 0.05 mm` FK geometric discrepancy). Implemented an adaptive **Damped Least Squares (DLS) Jacobian IK solver** with null-space joint-limit avoidance, achieving **`0.255 mm` TCP RMSE** in 8.0 mean iterations.
- **Collision-Free Planning & Minimum-Jerk Trajectory**: Built a bi-directional **RRT-Connect** planner with randomized shortcut pruning in 5-D C-space (**`100%`** obstacle-avoidance success in **`30.6 ms`**, **`-19.6%`** path length), paired with monotonicity-preserving **$C^2$ quintic polynomial time parameterization** that reduced peak angular acceleration by **`83.9%`** and RMS jerk by **`88.0%`**.
- **Residual OSC-RL & Sim-to-Real Safety Gate**: Formulated a **Residual Operational-Space Control (OSC-PPO)** environment with dynamics domain randomization (`±20%` damping, `±15%` actuator stiffness) and deployed a **Sim-Before-Real physics safety gate** to pre-audit contact forces and velocity bounds prior to UART execution on physical DOFBOT-SE hardware.

---

## 二、面试官必问的 8 个核心深挖问题与满分回答

### Q1：你在 MJCF 建模时是怎么保证虚拟机械臂和真实 DOFBOT-SE 坐标系完全一致的？遇到过什么坑？
**回答要点**：
1. **运动学参数与旋向对齐**：实测大臂 `82.85mm`、小臂 `82.85mm`、腕部至夹持中心 TCP `160.0mm`、肩高 `105.0mm`；真实舵机中位为 `[90°, 90°, 90°, 90°, 90°]`，且 `2/3/4` 号舵机在 STM32 底层做了 `180 - angle` 反向映射。我在 MJCF 中将 `joint2~4` 的旋转轴设为 `axis="-1 0 0"`，确立精确映射 $q_1 = \text{rad}(s_1 - 90^\circ)$，$q_{2,3,4} = \text{rad}(90^\circ - s_{2,3,4})$，通过单元测试在全空间验证了 MuJoCo `site_xpos` 与几何正运动学公式误差 `< 0.05 mm`。
2. **真实踩坑案例**：
   - 最初平行夹爪指尖盒碰撞体比 TCP 中心多探出 `29 mm`，导致低位抓取 `Z=20 mm` 时指尖穿透地面引发假阳性碰撞拦截；通过修正指尖包络至 TCP 前 `9 mm` 并配置非相邻连杆 `<contact><exclude>` 排除了内部舵机支架干涉。
   - Windows 中文路径下 MuJoCo C 接口 `MjModel.from_xml_path` 因 ANSI `fopen` 报错，改为 UTF-8 读取后调用 `from_xml_string` 彻底解决跨平台路径问题。

### Q2：既然这台机械臂有几何解析逆解，为什么还要做阻尼最小二乘雅可比（DLS-IK）和零空间投影？
**回答要点**：
1. 几何解析解依赖理想平面连杆假设，难以直接融入**任务空间多目标软约束**（例如同时权衡三维位置误差与末端接近轴姿态向量 $e_{\text{rot}} = z_{\text{cur}} \times z_{\text{des}}$）以及**操作空间实时微分速度控制（OSC）**。
2. 普通雅可比伪逆 $J^\dagger = J^T(JJ^T)^{-1}$ 在机械臂完全伸直等**奇异位形**附近 $\det(JJ^T) \to 0$，会导致关节角速度趋于无穷大。我引入了 **Yoshikawa 可操作度指标** $w = \sqrt{\det(J_p J_p^T)}$，当 $w < 0.004$ 时自适应放大阻尼因子 $\lambda$：
   $$\Delta q = J^T (J J^T + \lambda^2 I)^{-1} e + (I - J^\dagger J)(-\alpha \nabla H_{\text{limit}}(q))$$
   既保证了奇异区数值稳定，又利用零空间投影矩阵 $(I - J^\dagger J)$ 在不影响末端精度的前提下把冗余自由度拉回关节量程中心。

### Q3：双向 RRT-Connect 相比单向 RRT 好在哪里？Shortcut 剪枝和五次多项式是怎么配合的？
**回答要点**：
1. 单向 RRT 在目标点位于狭窄抓取姿态时收敛慢；**RRT-Connect** 同时从起点 $q_{\text{start}}$ 和终点 $q_{\text{goal}}$ 生长两棵树，每步扩展后另一棵树执行贪心连续 `Connect` 直至受阻，实测跨障碍规划时间压缩至 **`30.6 ms`**。
2. 采样树生成的原始路径带有锯齿折返，若直接拟合高阶多项式容易产生剧烈龙格过冲（Runge Phenomenon）甚至擦碰障碍物。因此我设计了两阶段后处理：
   - 先用 **随机捷径剪枝（Shortcut Pruning）** 对无碰撞节点对直接连线，削减 `19.6%` 冗余折弯；
   - 再在中间节点采用**保单调中心差分速度分配**（相邻段斜率异号时强制速度过零防过冲！），逐段求解边界位置/速度/加速度连续的**五次多项式**，使峰值角加速度下降 `83.9%`、RMS Jerk 下降 `88.0%`。

### Q4：强化学习部分为什么不直接输出 5 个关节角，而要用“操作空间 + 残差强化学习（Residual OSC-PPO）”？
**回答要点**：
我在项目里做了严格对比实验：
1. **纯关节空间 PPO** 在前 3 万步成功率几乎为 `0%`（平均末端残差 `>90 mm`），因为策略网络必须先花费大量样本隐式拟合高度非线性的三角函数正运动学映射。
2. 改用 **3D 操作空间动作（OSC）** 后，策略网络直接输出三维笛卡尔偏移 $\Delta p \in \mathbb{R}^3$，底层由 DLS 雅可比实时解算为关节增量，样本效率提升一个数量级。
3. 进一步引入 ICRA 经典的 **Residual RL** 结构 $u = u_{\text{nominal}} + \pi_\theta(s)$：名义比例吸引器负责基础趋近（单独运行时会 `100%` 撞上中央障碍柱），PPO 神经网络仅需专注学习障碍物附近的局部三维拱形绕障残差场，仅用 4 万步（CPU 约 2 分钟）即将零碰撞绕障成功率提升至 `66.7%`（继续训练至 10 万步可达 `90%+`）。

### Q5：Sim-to-Real 迁移最大的鸿沟（Sim2Real Gap）来自哪里？你在代码里是怎么缓解的？
**回答要点**：
主要来自两个层面：**感知几何误差**与**舵机执行器动力学失配**（总线舵机存在死区、`1°` 分辨率量化误差约 `2.77 mm`、摩擦阻尼随温度负载变化）：
1. **训练侧（Domain Randomization）**：每个 Episode 对关节阻尼施加 `±20%` 随机扰动、对位置伺服刚度 $K_p$ 施加 `±15%` 扰动，并随机化初始位姿与障碍物位置，迫使策略不依赖单一理想动力学参数；同时加入动作平滑惩罚项 $-0.02\|a_t - a_{t-1}\|_2^2$ 抑制高频指令抖振。
2. **部署侧（Sim-Before-Real Safety Gate + 位置伺服抽象）**：选用增量关节位置指令而非力矩直驱（适配低成本串口总线舵机无力矩环的特性），并在串口下发前强制通过 MuJoCo 窄相碰撞与最大角速度安全网关预审，动作完成后调用 `Arm_serial_servo_read` 回读真实关节角闭环校验。
