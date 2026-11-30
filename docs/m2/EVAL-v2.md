# M2 评测协议 v2 —— 首步动作误差与任务几何阈值

> 状态：**冻结 v2，2026-11-30**。仅适用于 `m2-action-error-v2` 和下一次
> 留出采集；不追溯适用于 `m2-action-error-v1` 或 2026-11-30 的记录。
> 本协议不授权硬件、实机推理或运动。

## 1. 为什么需要 v2

v1 的 `action_mae` 是 50 步 chunk、所有步、所有维度的均值（2026-11-30：
0.1680 rad）。这个量把首步预测误差和长时程漂移混在一起，无法直接映射到
货架槽位的放置容差。v2 新增 `action_mae_first_step`，把门禁放在策略对
**下一控制步**的预测上；v1 的 50 步均值保留为信息性指标，不设阈值。

## 2. 指标（v2）

| ID | 定义 | 单位 | 聚合 |
|---|---|---|---|
| `action_mae_first_step` | 每个留出帧 chunk step 0 的预测动作与记录动作的绝对误差，按 7 维平均 | rad（第 7 维为夹爪 m） | 所有留出帧的均值 |
| `action_mae` | v1 定义，保留为信息性指标 | rad | 所有帧、chunk 步、维度均值 |

规则：

- 样本 JSONL 每行新增 `action_mae_first_step_rad`，必须是有限数；chunk
  step 0 不允许是 padding，否则评估失败。
- 其它 v1 规则不变：绝对关节位置、同一 pre/post processor、seed 0、
  checkpoint hash、NaN/Inf 失败；失败样本不得静默丢弃。

## 3. 阈值与来源

**阈值：`action_mae_first_step` 均值 ≤ 1° = 0.017453292519943295 rad。**

推导（不引用 2026-11-30 的 0.1680 rad 或任何旧评估结果）：

- `merchandise_organizing` 声明的槽位 footprint 为 0.12 m × 0.10 m
  (`environment.yaml`，design declaration，未实测)；
- 假设商品 footprint 不超过槽位的 80%，则短边每侧至少 10 mm 放置余量；
- 放置位姿的有效力臂按约 0.6 m 计（PiPER X 级，不是全伸展最坏值）；
- 10 mm / 0.6 m = 0.0167 rad ≈ 0.95°；取整数上限 1°，在 0.6 m 处约
  10.5 mm（比 10 mm 余量宽约 5%，在未实测的 design declaration 不确定度内）。

操作员于 2026-11-30 接受该推导。阈值必须在**下一次留出采集之前**写入
suite；不得依据 2026-11-30 的结果回填或放宽。

前提与失效条件：

- 采集前必须实测/确认：槽位 footprint、商品包络、机器人底座安装偏移和
  放置位姿的有效力臂。
- 若有效力臂 > 0.6 m 或单侧余量 < 10 mm，1° 不再满足任务几何；必须在
  **采集前**新建 v3 suite 并收紧阈值，不得沿用 v2。
- URDF 关节原点链到 link6 约 0.67 m（全伸展），因此 0.6 m 是放置位姿的
  假设，不是全伸展上界；采集前必须验证。

## 4. 数据与划分

- 下一次采集产生**新的**留出 episode；`ep_0050` 已用于 2026-11-30 的
  评估，不得复用为 v2 留出集。
- 训练集仍可用现有 50 集，但新的训练配置必须显式列出新的留出 episode，
  且不得与训练集重叠。
- own-real 只接受 `truth_source=bus_read`；每集 `measurements.jsonl` 必须在。
- 采集需要单独的 per-session 操作员授权；本协议和任何自动化都不触发采集
  或运动。

## 5. 运行与报告

- 用 `jcheng-eval teacher` 对新的留出集导出 `jcheng.m2.eval.sample.v1`
  JSONL（含 `action_mae_first_step_rad`），固定 seed 0 和 checkpoint hash。
- `jcheng-benchmark run --spec docs/m2/suites/m2-action-error-v2.yaml`。
- 只有 benchmark report 为 `pass` 才能写 “benchmark verified”；learning 的
  `eval.json` 仍只是研发记录。
- **不得**用 v2 suite 评估 2026-11-30 的 `samples.jsonl`；那次数据在阈值
  注册前已采集，回测结果不构成验收。

## 6. 非目标

- 闭环成功率、抓取成功率、安全性、e-stop、碰撞、力矩或硬件寿命。
- 跨机器人/跨动作空间迁移。
- 用训练 loss 或 v1 的 50 步均值代替 v2 门禁。
