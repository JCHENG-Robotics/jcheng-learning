# M3 计划 — 推理意图

> 状态：**核心、契约、Jazzy 节点与 mock 闭环已实现（2026-11-30）**。核心
> 本身不启动节点、不发布或订阅话题、不加入 DDS、不持租约、不碰硬件，也不
> 加载模型；节点在域 42 发布 intent。`jcheng-interfaces` 契约、`capability.yaml`
> 变更与 mock 集成三项均已完成；生产域 42 中继部署、策略质量与实机仍为
> open。mock 闭环见 `evidence/20261130_m3-closed-loop/`。

## 1. 边界

M3 的推理节点计划运行在操作员笔记本/容器（ROS 2 Jazzy，域 42），把观测交给
策略，发布**意图**；系统层仍是唯一运动来源，负责租约、仲裁、限位、死区和停止
锁存。本仓库现在提供 ROS-free 决策核心、`SkillIntent` 映射和 Jazzy 薄节点：

- 节点只发布 intent（域 42），不持租约，不调用系统运动接口，不打开设备；
- 模型加载与图像解码只在运行时 adapter 里（torch/lerobot 可选）；
- system `SkillIntake` 与域 42 观测中继不在本仓库；它们在 `jcheng-system` /
  `jcheng-perception`，本地 mock 闭环已验证（L2），生产部署仍未验证；
- 没有任何运动路径或硬件声明。

`capability.yaml` 已切到 `safety.class: intent_source`、scopes
`[arm, gripper]`、`max_rate_hz: 5`、`deadman_ms: 500` 和域 42 runtime；契约
是 `jcheng-interfaces` v0.5.0（hash `d2185f40…`）。

## 2. 交付

`src/jcheng_learning/inference/`：

| 模块 | 内容 |
|---|---|
| `models.py` | `Observation`、`InferenceSettings`、`IntentProposal`、`PolicyLike` 协议、稳定拒绝码 |
| `artifact.py` | `ModelArtifact.open(path, expected_sha256)`：校验 `model.safetensors` 哈希，失败即拒绝，无 fallback |
| `core.py` | `InferenceCore.propose(observation, now_ns=...)`：时钟/新鲜度/状态/truth/速率/动作形状/限位/步长检查，产出一个有界提案 |
| `skill_intent.py` | `build_skill_intent(...)`：把提案映射为 `jcheng_interfaces/msg/SkillIntent.msg` 的 body（关节展平 + 每步 gripper + provenance）；不导入 ROS，18 个测试 |

`ros2_ws/src/jcheng_learning_inference/`：Jazzy 节点、SmolVLA adapter、参数样例
和 7 个 ROS 测试（`ros-jazzy` CI，含执行器并发用例）。

策略适配器（SmolVLA 真实推理）在节点侧：核心只依赖
`PolicyLike.predict_chunk(observation) -> steps × dims`；节点负责 checkpoint
加载、图像解码和 chunk 输出；测试用 `FakePolicy`。

提案是 `jcheng.learning.intent-proposal.v1` 的纯数据对象：50×7 的绝对关节
位置（rad）加 gripper（m）、逐步增量时间、速度/时长上限、artifact 哈希、
profile 版本、观测时间戳和 `clamped` 标记。它**不是**轨迹命令，也不是测量。
`build_skill_intent` 只生成契约 body；`std_msgs/Header` 与 `ContractVersion`
由 Jazzy 节点补齐。

## 2.1 契约状态（2026-11-30）

- `jcheng-interfaces` 提案 PR #25 已合并（`d3a50e1`），IDL PR #26 已合并
  （`ffc2272`）：新增 `SkillIntent.msg`，契约 hash
  `sha256:d2185f4036e1c246c51d916c98c601811b7b9f458abeb770a9f7dab36e972027`，
  版本 **0.5.0**。
- **`v0.5.0` tag 已创建**（2026-11-30，`ffc2272`）；learning 的 pin 已迁到
  `>=0.5,<0.6`、hash 同上。
- 节点已实现并启用 `capability.yaml`（`intent_source`、scopes
  `[arm, gripper]`、5 Hz、500 ms deadman、域 42、`/jcheng/intent/skill`）。
  system `SkillIntake` 与域 42 观测中继已在其他仓库实现，mock 闭环已跑
  （`evidence/20261130_m3-closed-loop/`）；生产部署仍未验证。
- 细节见 [01-NODE.md](01-NODE.md)。

## 3. fail-closed 矩阵

| 拒绝码 | 条件 | 行为 |
|---|---|---|
| `invalid_clock` | `now_ns`/`timestamp_ns` 非正或非整数 | 不产出 |
| `future_observation` | 观测时间晚于 `now_ns` | 不产出 |
| `stale_observation` | 观测年龄 > `max_observation_age_ms`（默认 250 ms） | 不产出 |
| `unmeasured_state` | 默认要求 `truth=measured` | 不产出 |
| `invalid_state` | 维度不符或含 NaN/Inf | 不产出 |
| `rate_exceeded` | 距上次成功提案 < `1/max_rate_hz`（默认 1 Hz） | 不产出，也不消耗预算 |
| `policy_error` | adapter 抛出任意异常 | 不产出 |
| `invalid_action` | chunk 长度/维度不符或含 NaN/Inf | 不产出 |
| `step_too_large` | 首步对 measured state 或 chunk 内相邻步的增量 > `max_step_rad`（0.1）/ `max_gripper_step_m`（0.01 m） | 拒绝整个 chunk |
| `profile_incomplete` | 关节或 gripper 限位/闭合开放位置缺失 | 构造核心时拒绝 |
| `profile_mismatch` | state/action 空间名称或单位不一致、policy 维度不符 | 构造核心时拒绝 |
| `chunk_mismatch` | policy chunk 长度与 settings 不符 | 构造核心时拒绝 |
| `artifact_missing` / `artifact_mismatch` / `artifact_hash_invalid` | 权重缺失、哈希不符或期望值格式错误 | 拒绝启动 |

超出关节包络的值会**夹紧**到 profile 限位并在 `clamped` 中标记；原始值保留在
`raw_positions` 供审计，但不得发布。夹紧之后的增量仍受步长检查约束。

## 4. 设计决定

- **提案单位是 chunk，不是单步。** 策略输出 50 步；节点可以直接把它映射为
  系统的轨迹意图，而不是每秒发一个孤立目标。
- **状态必须 measured。** `/joint_states` 式的命令缓存不能作为推理输入；这与
  M2 的 `truth_source=bus_read` 规则一致；该标签必须由独立测量证据支持
  （见 [ERRATA](../ERRATA.md)）。
- **观测年龄与速率是学习侧的死区。** 系统层还有自己的 deadman 和租约；两层
  都 fail closed，不能互相替代。
- **限位来自 profile，不来自策略。** `piper_x` 的关节范围和 gripper 行程是
  profile 数据；缺失即拒绝，不做默认假设。
- **拒绝码稳定。** 运行时日志、测试和后续 benchmark 可以按码断言，不需要
  解析自然语言。
- **不持租约。** 核心不知道租约是否存在；系统层拒绝无租约的意图。

## 5. 契约优先顺序（未完成）

1. 在 `jcheng-interfaces` 提案意图/观测契约：复用现有
   `MotionCommand`/`JointTrajectory`，还是新增 skill-intent 类型？先写 proposal，
   不改 tag。
2. 同一个 PR 更新 `capability.yaml`（`intent_source` 或 `motion_source`、scopes、
   `max_rate_hz`、`deadman_ms`、`runtime` 域 42）和本文/`ARCHITECTURE.md`。
3. 实现 Jazzy 薄节点：订阅观测、加载并校验 artifact、发布意图；核心逻辑仍留
   在本仓库。
4. mock 集成证明：无租约不发布、stale 不发布、系统限位与死区生效、哈希不符
   拒绝启动。
5. 实机只读、再实机运动，均需单独授权；M4 之前不做硬件有效性声明。

## 6. 开放问题

- 意图消息的最终形状与 topic 名（契约决定，不在本仓库猜）。
- 观测来源：系统 `RobotState`（measured、总线）还是 perception 的时间戳流；
  图像与状态的同步边界。
- 速率、步长、观测年龄的数值需要和系统 limits 对齐，并由 manifest 固定。
- 真实 SmolVLA adapter 的输出选择（chunk 第一步还是整段）与图像预处理；
  它属于运行时节点，不属于核心。
- 训练集与部署时的相机、动作包络差异；`piper_x` profile 的版本升级会改变
  限位与哈希。

## 7. 不做什么

- 节点只在域 42 发布 intent；不加入域 0/41/43，不发布运动或厂商话题。
- 不调用系统运动接口、不持租约、不写设备。
- 核心不导入 torch/lerobot；只有运行时 adapter 加载权重。
- 不把提案写成轨迹、测量或安全保证。
- 不因为“核心/节点测试通过”就声称 M3 完成或可实机运行。

## 8. 证据与命令

```bash
python3 -m pytest -q tests/test_m3_inference_core.py   # 32 tests
python3 -m pytest -q tests/test_m3_skill_intent.py     # 18 tests
bash scripts/check_repo_gate.sh
```

ROS 侧由 `ros-jazzy` CI 构建 `jcheng-interfaces` v0.5.0 和节点，并运行
`colcon test --packages-select jcheng_learning_inference`（7 tests；fake
policy、mock 话题，无硬件）。节点设计/状态见 [01-NODE.md](01-NODE.md)。
