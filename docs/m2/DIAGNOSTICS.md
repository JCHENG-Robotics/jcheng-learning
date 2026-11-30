# M2 诊断分析（A：shadow rollout，C：过拟合对照）

> 状态：v1，2026-11-30。**不是** [EVAL.md](EVAL.md) v1 的一部分，不修改冻结
> 协议，不产生验收结论，也不授权硬件。本文只回答两个研发问题：
> 0.168 rad 的 teacher-forced 误差在自条件（self-conditioning）下如何累积，
> 以及该 checkpoint 是否只是记住了训练集。

## 1. 为什么单独成文

EVAL.md v1 明确规定"不使用训练集帧做评估"，并且把 `action_mae` /
`action_rmse` 定义为 teacher-forced 逐帧指标。这里的两项分析都超出了该定义：

- **A（shadow rollout）** 把预测动作回灌为下一步状态，衡量误差累积；
- **C（过拟合对照）** 在训练集帧上做 teacher-forced，只用于和留出集比较。

因此两者不进入 benchmark suite、不设阈值、不产生 `pass` / `fail`；报告只记录
曲线、比值与限制。正式验收仍由 `jcheng-benchmark` 按预注册 suite 执行。

## 2. A — shadow rollout

`jcheng-eval rollout` 重放一个完整 episode。两种模式都只回放**录制帧**，没有
plant、接触或动力学模型，也不连接机器人。

| 模式 | 观测 | 状态 | 含义 |
|---|---|---|---|
| `feedback` | 录制帧 | `s_{t+1} = a_pred_t`（预测动作回灌） | 每步重规划；衡量状态自条件与漂移 |
| `chunked` | 录制帧 | 录制状态，每个 chunk 边界回锚 | chunk 内开环执行；衡量 50 步内的误差增长 |

指标（动作单位：6 关节 rad + gripper m，聚合时混合单位）：

| 字段 | 定义 |
|---|---|
| `error_by_step` | `feedback` 每步首动作的 MAE（7 维平均），长度 = episode 帧数 |
| `state_error_by_step` | `feedback` 每步回灌状态与录制状态的 MAE；含一步自然运动 |
| `error_by_chunk_step` | `chunked` 内第 k 步的 MAE（k = 0…49），跨 chunk 聚合 |
| `count_by_chunk_step` | 每个 k 的有效帧数；episode 末尾的 padding 步被排除 |
| `first_step` / `first_10_mean` / `last_10_mean` / `last_to_first_ratio` | `feedback` 曲线的摘要 |
| `windows` | 曲线 10 等分窗口的 MAE |
| `per_dim_mae` | 每个动作维度的 MAE |

命令：

```bash
jcheng-eval rollout \
  --checkpoint <checkpoint>/pretrained_model \
  --dataset <lerobot-val> \
  --out <rollout.json> \
  --jsonl <rollout-samples.jsonl> \
  --modes both --split held_out --seed 0
```

输出 schema 为 `jcheng.m2.rollout.v1`，逐步行为
`jcheng.m2.rollout.sample.v1`。

边界与限制：

- 视觉永远是录制帧；状态漂移后图像不再与状态一致。这是 shadow rollout 的
  固有偏差，不是真实闭环。
- 因此该曲线量化"状态条件敏感度 + 误差累积"，不能当作成功率、稳定性或
  硬件行为。
- gripper 与关节单位不同，聚合值只用于同一实验内的相对比较。

## 3. C — 过拟合对照

同一 checkpoint、同一推理 seed，在**训练集**抽 388 帧（与留出集 ep_0050 帧数
相同）做 teacher-forced；同时重跑留出集。训练集抽样使用 `--sample-mode uniform`
（seeded、无放回、排序），避免只看第一个 episode。

```bash
jcheng-eval teacher \
  --checkpoint <checkpoint>/pretrained_model \
  --dataset <lerobot-train> --samples 388 --sample-mode uniform \
  --split train --seed 0 --out <overfit-train.json> --jsonl <overfit-train.jsonl>

jcheng-eval teacher \
  --checkpoint <checkpoint>/pretrained_model \
  --dataset <lerobot-val> --samples 388 \
  --split held_out --seed 0 --out <holdout.json> --jsonl <holdout.jsonl>
```

`jcheng.m2.eval.v1` 的 `action_mae` / `action_rmse` 定义保持不变，因此留出集数字
可与 2026-11-30 的正式记录直接对照。新增字段：

- `action_mae_valid` / `action_rmse_valid` / `per_dim_mae_valid`：排除
  `action_is_pad` 标记的 padding 步。EVAL.md 的原始指标把 episode 末尾被
  clamp 的目标也算在内（ep_0050 末尾 49 帧受影响），诊断比较使用 `*_valid`。
- `valid_steps` / `padded_steps` / `mae_by_step` / `count_by_step`：padding
  覆盖范围与 chunk 内逐步误差。

判断方式：如果训练集误差显著低于留出集（比值远小于 1），说明策略至少部分
记住了训练帧；如果两者接近，则不是简单的记忆。无论哪种结果都**不是**验收，
也不能外推为闭环能力。

## 4. 证据与结果

结果与命令记录在
[evidence/20261130_m2-diagnostics/](../../evidence/20261130_m2-diagnostics/README.md)。
该目录只放指标 JSON/JSONL、哈希与限制，不含数据集、图像或权重。

## 5. 允许与不允许的表述

允许：

- "shadow rollout 下，MAE 从第 0 步的 x 增长到第 387 步的 y"；
- "训练集 teacher-forced MAE 是留出集的 n 倍"；
- "在该诊断下误差没有/出现了累积"。

不允许：

- 把任何诊断数字写成成功率、闭环有效性、安全性或硬件验证；
- 用诊断结果替代 `jcheng-benchmark` 的预注册阈值；
- 在训练集上看到更小误差就宣称"泛化良好"。
