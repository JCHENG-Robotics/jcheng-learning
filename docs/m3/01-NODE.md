# M3 节点设计 — Jazzy 薄封装（契约 v0.5.0 已就绪）

> 状态：**设计，未实现**。ROS-free 核心、`SkillIntent` 契约与 `v0.5.0` tag
> 已完成，learning 已 pin v0.5.0；`capability.yaml` 仍为 `offline`，等本节点
> 的 PR 在同一个 change 里启用。本文记录节点边界与启用顺序。

## 1. 目标与非目标

目标：一个 ROS 2 Jazzy 薄节点，把 `jcheng_learning.inference` 的提案映射为
`jcheng_interfaces/msg/SkillIntent`，发布到域 42 的
`/jcheng/intent/skill`。核心决策、限位、步长和拒绝码都在已合并的
ROS-free 核心里；节点只负责观测组装、模型适配、消息封装和发布。

非目标：运动执行、租约、仲裁、停止锁存、成功率、硬件验证。节点不持租约，
不调用系统运动接口，不打开设备，不加入域 0/41/43。

## 2. 包与进程

建议 `ros2_ws/src/jcheng_learning_inference`（Jazzy），节点名
`inference_node`，入口 `jcheng_learning_inference.node:main`。核心逻辑仍
在 `jcheng_learning.inference`，节点不复制决策代码。

参数（全部显式，无隐式默认部署）：

| 参数 | 说明 |
|---|---|
| `profile_id` | `piper_x`；必须与 checkpoint 训练 profile 一致 |
| `checkpoint` | `/opt/jcheng/models/<artifact>/checkpoints/008000/pretrained_model` |
| `expected_model_sha256` | policy card 的 `model.safetensors` 哈希；不符即退出 |
| `model_id` | policy card 的 `policy_id` |
| `profile_hash` | 部署 profile 的哈希；来自系统 profile，不是 learning profile 版本 |
| `state_topic` | `/jcheng/telemetry/state`（域 42 中继，`truth=measured`） |
| `top_topic` / `wrist_topic` | 域 42 的压缩图像中继（`top`、`left_wrist`） |
| `max_rate_hz` / `deadman_ms` | 2 Hz 标称 / 500 ms；与 manifest 一致 |
| `observation_age_max_ms` | 250 ms |
| `max_step_rad` / `max_gripper_step_m` | 0.1 / 0.01 |

## 3. 数据流

```text
/jcheng/telemetry/state (measured, 10 Hz) ─┐
top + left_wrist relay (stamped) ──────────┤
                                           ▼
                          Observation(timestamp = min(state, image stamps),
                                      state = measured joints+gripper,
                                      truth = "measured",
                                      images = decoded frames)
                                           │
                                           ▼
                 InferenceCore.propose(observation, now_ns)
                                           │  IntentProposal (50×7) or refusal
                                           ▼
                 build_skill_intent(proposal, ...)  → SkillIntent body
                                           │  + header(stamp=now) + contract
                                           ▼
        /jcheng/intent/skill (domain 42, best effort, depth 1) ≤ 2 Hz
```

节点必须使用**同一时钟域**做观测年龄与速率检查（`time.monotonic_ns()`）；
`header.stamp` 与 `observation_stamp` 只用于延迟/provenance，跨主机时钟不作
安全判据。

图像：两路都必须存在且足够新；任一路缺失或超过 `observation_age_max_ms` 就
不发布。节点不重写 stamp，不做插值或重建。

## 4. fail-closed 行为

| 条件 | 行为 |
|---|---|
| artifact 缺失/哈希不符 | 启动失败，非零退出；无 fallback 模型 |
| profile/action space 不完整 | 启动失败 |
| 状态 `truth != measured` 或过期 | 不发布；记录拒绝码 |
| 图像缺失/过期 | 不发布 |
| 核心拒绝（任一 reason code） | 不发布；记录 code；继续运行 |
| `SkillIntent` body 形状不符 | 不发布；这是实现错误，记录并降级 |
| 发布异常/内部错误 | 停止发布；不重试到下一帧的旧数据 |
| 契约 hash 与启动参数不符 | 启动失败 |

节点不产生“停止意图”；没有新 intent 时系统 deadman 停止。系统租约、限位、
停止锁存仍是唯一权威。

## 5. 契约启用（tag 之后）

以下改动在节点 PR 中完成（`v0.5.0` 契约已就绪）：

1. `capability.yaml`：
   - `contract.interfaces: ">=0.5,<0.6"`，`contract_hash:
     "sha256:d2185f40…e972027"`；
   - `safety.class: intent_source`，`scopes: [arm, gripper]`，
     `requires_lease: true`，`max_rate_hz: 5`，`deadman_ms: 500`；
   - `runtime.ros_domains: [42]`，
     `publishes: ["/jcheng/intent/skill"]`，
     `subscribes: ["/jcheng/telemetry/state", "<top relay>", "<wrist relay>"]`。
2. `src/jcheng_learning/version.py` 的 `CONTRACT_HASH` 同步；
   `tests/test_contract.py` 的 pin 断言同步；必要时 bump repo `VERSION`。
3. 节点包、launch/参数样例（不含 DDS 配置文件；RMW 由系统提供）。
4. 文档：`docs/ARCHITECTURE.md` §4、`docs/INTEGRATION.md` §3、README/ROADMAP。

## 6. 测试

- 已有：核心 32 个测试、`build_skill_intent` 18 个测试（无 ROS/torch）。
- 节点单元：fake publisher/subscriber，验证无租约不发布、stale 不发布、
  hash 不符启动失败、clamp/step 拒绝、deadman 间隔。
- mock 集成：系统 `SkillIntake` 的拒绝路径（无租约、hash、seq、deadman、
  stop latch）；这是 system 仓库的工作。
- 实机：M4 之后单独授权；本节不授权任何运动。

## 7. 前置与开放问题

- ~~`v0.5.0` tag~~ 已完成（2026-11-30）。
- `/jcheng/telemetry/state` 的域 42 只读中继（system）。
- 相机域 42 中继（perception）：压缩/原始、QoS、stamp 语义。
- 系统 `SkillIntake` 的租约持有者：建议操作员/应用持有，learning 不持租约。
- 2 Hz 标称 / 500 ms deadman 与 1.67 s chunk 的重叠替换语义需 system 确认。
- SmolVLA adapter：使用训练时的 pre/post processor；取 chunk 第一步还是整段
  由节点参数决定；图像解码在本节点内。
- 跨主机时钟同步：没有实测上界时，`observation_stamp` 只作 provenance。
