# Benchmark suite 提案 — SmolVLA 离线动作误差

> 状态：**提案（2026-11-26）**。本文件只存在于 `jcheng-learning`，
> **没有修改 `jcheng-benchmark`**。正式 suite 由 benchmark 仓库 owner 评审后
> 落地；落地前不得声称“已通过 benchmark 验收”。

## 1. 为什么需要

M2 的 `jcheng.m2.eval.v1` 是 learning 侧的研发记录，不是正式验收。
按 2026-11-26 决策，正式验收必须由 `jcheng-benchmark` 用预注册 suite 执行。
本提案给出 suite 草案、样本格式和指标映射，供 benchmark 评审。

## 2. 指标映射

learning 侧每个留出帧输出一行 JSONL：

```json
{
  "schema": "jcheng.m2.eval.sample.v1",
  "sample_index": 0,
  "split": "held_out",
  "seed": 0,
  "steps": 50,
  "action_dim": 6,
  "action_mae_rad": 0.42,
  "action_rmse_rad": 0.55,
  "checkpoint_sha256": "sha256:...",
  "dataset_info_sha256": "sha256:..."
}
```

benchmark suite 使用 `kind: scalar`：

| Suite metric | source | aggregate | unit |
|---|---|---|---|
| `action_mae_rad` | `action_mae_rad` | `mean` | `rad` |
| `action_rmse_rad` | `action_rmse_rad` | `mean` | `rad` |

benchmark 还会给出 `count/p50/p95/max/min`；它们与 learning 的聚合口径一致
（逐帧、逐 chunk 步、逐维的均值）。

## 3. Suite 草案

- 排练（L1，synthetic）：
  [suites/m2-rehearsal-action-error-v1.yaml](suites/m2-rehearsal-action-error-v1.yaml)
- 正式（L4，recorded）：
  [suites/m2-action-error-v1.yaml](suites/m2-action-error-v1.yaml)

`thresholds` 目前为空：benchmark 会把空阈值 suite 判为 `inconclusive`，
这是正确的。正式阈值必须在**数据采集之前**写入 suite，并在 benchmark 的
`limitations`/commit message 中给出来源；不得在看到结果后补阈值。

## 4. 等级与数据来源

| Suite | level | data_source | 用途 |
|---|---|---|---|
| `m2-rehearsal-action-error-v1` | L1 | `synthetic` | 管线排练；永远不是策略/硬件证据 |
| `m2-action-error-v1` | L4 | `recorded` | 已录制 ArmPi 留出 episode 的正式离线评估 |

`L4` 不能用 synthetic 数据；`L1` 不能宣称硬件或闭环结果。这与
`jcheng-benchmark` 的 `BENCHMARK_PROTOCOL.md` 一致。

## 5. 交接步骤（待 benchmark 评审）

1. benchmark owner 在 `jcheng-benchmark/benchmarks/suites/` 添加 suite，
   保留本提案的 id 或说明改名。
2. learning 侧增加一个导出器，把 `jcheng.m2.eval.sample.v1` JSONL 写入
   外部数据集目录（不入 git）。
3. benchmark 用 `python -m jcheng_benchmark`（按该仓库 CLI）读取 JSONL，
   生成 report；报告记录 suite SHA-256、dataset SHA-256、checkpoint
   SHA-256、seed、host。
4. 只有 benchmark report 为 `pass` 才能在 M2 文档中写“benchmark verified”；
   learning 的 `eval.json` 仍然只是研发记录。

排练 suite 已用真实 benchmark harness 跑过 `seed0-samples.jsonl`：结果为
`inconclusive`（suite 无阈值，退出码 2），这是设计预期；报告在
`evidence/20261126_m2-sweep/benchmark-rehearsal-report.{json,md}`。

2026-11-30 正式运行：`m2-action-error-v1` 已用真实 harness 跑过正式留出集
（388 帧，suite SHA-256 `2f9f1237…`，dataset SHA-256 `0c557513…`），结果
`inconclusive`（无阈值，退出码 2），报告在
`evidence/20261130_m2-formal-train/benchmark-report.json`。阈值仍未注册；
下一次留出采集前必须在新 suite 版本中预注册，不能补到本次结果上。

2026-11-30 预注册 v2：新增 [EVAL-v2.md](EVAL-v2.md) 与
[suites/m2-action-error-v2.yaml](suites/m2-action-error-v2.yaml)。门禁改为
chunk step 0 的 `action_mae_first_step` 均值 ≤ 1°
（0.017453292519943295 rad），依据槽位 0.12 × 0.10 m、每侧 10 mm 余量和
0.6 m 有效力臂；**不引用** 2026-11-30 的 0.1680 rad。v2 只用于下一次新采集
的留出集，不得回测旧数据；`ep_0050` 不得复用。

## 6. 未决问题

- 正式阈值（v2）已注册为首步 MAE ≤1°；采集前需实测槽位、商品包络和
  有效力臂，确认 0.6 m 假设；若不符，必须在采集前升级 v3 并收紧阈值。
- 是否要求 per-joint 阈值？v1 只做整体 MAE/RMSE。
- 是否要求闭环成功率？M2 不要求；闭环留给 M4 受监督会话。
- 多 seed 是否各跑一个 suite？建议正式验收固定训练 seed，并附多 seed
  稳定性报告，不作为通过条件。
