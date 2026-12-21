# M2 计划 — 离线训练与评估（排练阶段）

> 状态：**M2.0 排练 harness 已实现**（2026-11-26）。这不是 M2 完成，也不是
> 有效策略；正式训练仍以已接受的数据集和预注册评测为前提。
> 本目录是 `docs/` 下的中文设计/协议材料；根文档保持英文。
>
> **勘误（2026-12-19，审计 F2-0004）。** 2026-11-30 数据集
> `own-real-piper_x-20261129-000004` 曾声明 `measured` +
> `truth_source=bus_read`，但 KIC 审计发现 `measurements.jsonl` 复制了
> `observation.state`；它不具备独立测量资格。旧权重、指标与原始证据保留，
> 当前校验将其判为 inconclusive，正式 M2 准入拒绝该旧复制状态导入。需要新的
> 独立测量数据集。见 [ERRATA](../ERRATA.md)。

## 0. 训练宿主决定（2026-11-26）

- **M2 训练继续在 RTX 3060 Laptop 6 GB 上进行。**
- **AGX Orin 64 GB 只做推理/感知宿主，不参与 M2 训练。**
- 原因：Orin 的 conda `lerobot` 环境是 0.4.4 / Python 3.10 / torch 2.8，
  与 M2 锁定的 LeRobot 0.7.0 / Python 3.12 不同；当前 GPU 又被 SAM3
  稳定性任务占满（99% / 76°C），训练会争抢算力并影响 SAM3。
- 2026-11-26 只读探测确认 Orin 输入为 18.984/19.000 V，19V 电源前提已满足；
  但这不改变“不用于训练”的决定。

## 1. 已确认的三项决策（2026-11-26）

| 决策 | 选择 |
|---|---|
| M2 第一个训练/评估对象 | **合成 ArmPi 管线排练**；不声称策略有效，等 own-real 数据再替换 |
| own-real 的 `state.truth` | **必须 `bus_read` measured**；命令缓存数据只用于格式测试，不用于训练 |
| 评测协议 | **learning 预注册 + `jcheng-benchmark` 正式验收**；训练指标不作为验收 |

## 2. M2.0 范围（已实现）

1. `jcheng-train rehearsal`：包装官方 `lerobot-train`，固定 seed、batch、steps，
   记录命令、版本、数据集哈希、checkpoint 文件哈希与训练日志。
2. `jcheng-eval`：teacher-forced 离线动作误差评估，输出
   `jcheng.m2.eval.v1` JSON。
3. Policy card：记录 base model、数据集、训练参数、checkpoint 哈希、评估结果、
   限制与“无硬件”声明；权重放 `/opt/jcheng/models/`，不入 git。
4. 证据：`evidence/20261126_m2-rehearsal/`。

不在 M2.0 范围：

- 正式训练收敛、超参搜索、策略质量声明。
- 实机推理、`ExecuteMotion`、DDS、lease 或任何运动路径。
- 修改 `jcheng-benchmark`；正式 benchmark suite 在策略进入验收时再提案。

## 3. 训练配置（排练）

| 项 | 值 |
|---|---|
| 数据 | 合成 ArmPi：train 3 eps / 240 frames；val 1 ep / 80 frames；2 相机；64×48 |
| Policy | `lerobot/smolvla_base`（450M，Apache-2.0） |
| Batch / optimizer updates | 8 / 20 |
| Seed | 0 |
| `empty_cameras` | 1（2 相机 → camera1/2 + 空相机） |
| 设备 | RTX 3060 Laptop 6 GB；torch 2.15.0+cu132；lerobot 0.7.0 |
| 峰值显存 | 3.53 GB（MVE-0 batch 8 为 3.14 GB；训练步含优化器状态） |
| 权重路径 | `/opt/jcheng/models/m2-rehearsal-20261126/` |

## 4. M2.0 结果

- 20 步训练完成；loss 4.972 → 1.199；20 步约 11 s（不含模型加载）。
- checkpoint `checkpoints/000020/pretrained_model`，10 个文件已哈希；
  `model.safetensors` = `sha256:14dee4d174de35a97e33f3c8832b1ed0b42e4e1d9a3059680386bcc2d6d633cb`。
- 留出 episode 的 teacher-forced 动作误差：MAE `0.4841` rad、
  RMSE `0.6379` rad（10 个样本 × 50 步 × 6 维）；这是排练指标，
  **不是成功率，也不是可用策略证据**。
- 有效 batch 64：`batch 8 × grad_accum 8`，20 次 optimizer 更新 =
  160 个 micro-batch；峰值 3.75 GB，总墙钟 105.9 s（含加载），
  MAE `0.4948` / RMSE `0.6520`。6 GB 可以逼近 batch 64，但没有速度收益；
  记录见 [evidence/20261126_m2-gradaccum/](../../evidence/20261126_m2-gradaccum/README.md)。
- 完整记录见 [evidence/20261126_m2-rehearsal/](../../evidence/20261126_m2-rehearsal/README.md)。

多 seed 稳定性（同一 train/val 数据，seed 0/1/2，固定评估 seed 0）：

| 指标 | 均值 ± 总体标准差 |
|---|---|
| `action_mae` | 0.4917 ± 0.0129 rad |
| `action_rmse`（逐帧 RMSE 的均值） | 0.6513 ± 0.0226 rad |
| final loss | 1.254 ± 0.041 |

seed 0 重跑得到相同的 `model.safetensors` 哈希与相同评估指标。记录见
[evidence/20261126_m2-sweep/](../../evidence/20261126_m2-sweep/README.md)。

## 5. M2 正式退出条件与验收结果（2026-11-30）

1. 使用一个已接受的数据集（`result: pass` 或经批准的 `inconclusive`），
   记录 `dataset_id` / `root_sha256` / `source_class`。
2. 训练可复现：固定 seed、batch、steps、依赖版本；重新运行产生相同
   train-record 结构（允许时间戳/耗时不同）。
3. checkpoint 与 policy card 有哈希；权重在 `/opt/jcheng/models/`，不入 git。
4. 评测协议已预注册（[EVAL.md](EVAL.md)），并在 `jcheng-benchmark` 中以同一
   指标定义做正式验收；learning 的 JSON 不是正式验收。
5. own-real 数据若进入训练，必须 `truth_source=bus_read` 且有每集独立测量证据；
   否则拒绝（2026-12-19 勘误：仅有标签或复制状态不构成独立测量）。
6. 无任何硬件运动路径；M4 之前不做硬件有效性声明。

验收结果：条件 1/2/3/6 满足；条件 5 的旧数据集来源已被 2026-12-19 勘误否定
（`measurements.jsonl` 复制状态，不构成独立测量；旧权重/指标保留）；条件 4 为
`inconclusive`——`m2-action-error-v1` 未注册阈值，benchmark 退出码 2。按预注册
规则，不得在看到结果后补阈值，因此 M2 不以策略质量通过关闭。总体验收结果
`inconclusive`，记录见
[evidence/20261130_m2-acceptance/](../../evidence/20261130_m2-acceptance/README.md)。

## 6. 风险

| 风险 | 影响 | 处理 |
|---|---|---|
| 合成数据没有科学价值 | 排练指标不可外推 | 只作为管线证据；政策/模型卡标 `rehearsal-only` |
| 6 GB 批量边界未二分 | 真实数据可能 OOM | 以 batch 8 起步；必要时梯度累积 |
| 评测是 teacher-forced | 不能代表闭环 | 正式验收交给 benchmark / M4 监督会话 |
| 训练数据未定 | M2 无法进入正式阶段 | 先接受 own-real 数据并确认独立测量证据（不是仅 `bus_read` 标签） |
| 评测后调参 | 指标不可信 | 协议冻结；变更需新协议版本并记录 |

## 7. 正式 M2 入口（2026-11-29；2026-11-30 已运行）

正式路径与排练分开。排练接受任意 LeRobot v3 根目录；正式入口只接受
`jcheng.m2.train-config.v1` 配置和已接受的 native 数据集。

```bash
# 仓库外 venv（门禁会扫描工作树，不扫描已安装包）
export UV_PROJECT_ENVIRONMENT="$HOME/.cache/jcheng-learning/venv"
uv sync --frozen --extra test --extra lerobot --extra video --extra training

# 只校验，不导出、不训练
uv run jcheng-train formal --config configs/m2/piper-x-own-real-v1.yaml \
  --dataset-root <native-root> --dry-run

# 导出训练/留出集并训练
uv run jcheng-train formal --config configs/m2/piper-x-own-real-v1.yaml \
  --dataset-root <native-root> --work-dir <export-root> --out <artifact-root>
```

首个配置：`configs/m2/piper-x-own-real-v1.yaml`。

| 项 | 值 |
|---|---|
| 数据集 | `own-real-piper_x-20261129-000004`（去重导入，时间戳重采样） |
| 规模 | 51 集 / 25,541 帧（`--dedup-images` 丢弃 586 个重复帧） |
| 状态真值 | 历史声明 `measured` + `bus_read`；**已由 2026-12-19 勘误更正**：旧 `measurements.jsonl` 复制状态，不构成独立测量（见 [ERRATA](../ERRATA.md)） |
| 划分 | `ep_0000`–`ep_0049` 训练（25,153 帧）；`ep_0050` 留出（388 帧） |
| 预算 | batch 8 × grad-accum 8，1000 optimizer updates = 8000 micro-batches |
| 产物 | `<artifact-root>` 下 train-record、日志和 checkpoint 哈希 |

入口的 fail-closed 条件：配置 schema 违约、`dataset_id`/root hash/profile/
source class 不符、own-real 非 `bus_read`、导入/复制状态来源、任一 episode
缺少独立测量证据、划分重叠或含未知 episode、输出或导出目录已存在。对
`truth_source=bus_read`，每集必须有有效 `measurements.jsonl`（非状态来源、
`independent` 不为 false、有限 `positions_rad` 覆盖 episode 时段）；满足证据
的真实独立对照样本会被准入，状态派生或旧复制状态样本被拒绝。训练记录写入
配置哈希、冻结划分、两份导出（含 `meta/info.json` 哈希）和 checkpoint 哈希。

当前状态：**正式训练已于 2026-11-30 完成，seed-0 重跑验证了结构一致且权重逐位
相同**（见第 8 节）。训练指标仍不是验收；`jcheng-benchmark` 按预注册 suite
运行的结果为 `inconclusive`（suite 无阈值，exit 2），因此策略质量未验证，
M2 不以质量通过关闭。验收记录见
[evidence/20261130_m2-acceptance/](../../evidence/20261130_m2-acceptance/README.md)。

## 8. 正式训练结果（2026-11-30）

- 配置 `configs/m2/piper-x-own-real-v1.yaml`（sha256 `526c8ff4…`），数据集 pin
  `sha256:262318c9…baf36859`，划分 ep_0000–0049 / ep_0050 与预注册一致。
- 环境：RTX 3060 Laptop 6 GB；lerobot 0.7.0（`training,smolvla` 额外依赖）、
  transformers 5.22.2、torch 2.15.0+cu132；`HF_HUB_OFFLINE=1`（基座权重已缓存）。
- 8000 micro-batches / 1000 optimizer updates，seed 0，1.23 micro-batch/s，
  6498 s（约 1 h 48 min）；最后记录 loss `0.109`；峰值 3.80 GB。
- 最终 checkpoint `008000`，`model.safetensors` =
  `sha256:29de9ffe…b25ec4`；checkpoint 与 policy card 均有哈希，权重在
  `/opt/jcheng/models/m2-formal-piper-x-v1-20261130/`。
- 留出 ep_0050 全部 388 帧的 teacher-forced 误差：MAE `0.1680` rad、
  RMSE `0.2557` rad（7 维、chunk 50）。
- 两次环境失败（缺 `accelerate`、缺 `transformers`）的 record 原样保留；
  正式运行用 `--reuse-exports` 复用并校验首轮导出，三份记录的
  `meta/info.json` 哈希一致。
- 可复现重跑（同配置、seed 0、8000 micro-batches，新 `--out`）：耗时
  6503.5 s；train-record 结构、参数和导出哈希一致；10 个 checkpoint 文件中
  9 个逐位相同，只有 `train_config.json` 因输出路径/时间不同；最终
  `model.safetensors` 与首轮完全相同。重跑记录的 `git_dirty: true` 来自
  同一 checkout 中另一执行者的未提交 diagnostics 改动，训练代码未变。
- 证据：[evidence/20261130_m2-formal-train/](../../evidence/20261130_m2-formal-train/README.md)；
  验收记录：[evidence/20261130_m2-acceptance/](../../evidence/20261130_m2-acceptance/README.md)。

## 9. 诊断分析（2026-11-30）

正式训练后新增两项诊断，协议见 [DIAGNOSTICS.md](DIAGNOSTICS.md)。它们**不属于**
冻结的 EVAL.md v1，不产生验收结论：

- **A — shadow rollout**（留出 ep_0050，388 步）：`feedback` 模式把预测动作回灌
  为下一状态，平均 MAE **0.462 rad**；首 10 步 0.079、末 10 步 0.272（3.44×）。
  `chunked` 模式每 50 步回锚，chunk 内误差从 0.065 增长到 **0.253 rad**（3.9×）。
  388 步全部有限，未出现 NaN/Inf。
- **C — 过拟合对照**：训练集随机 388 帧 `action_mae_valid` **0.1333 rad**，
  留出集 **0.1755 rad**（比值 0.760）；留出集重跑精确复现 0.1680 rad 的正式
  记录。

证据：[evidence/20261130_m2-diagnostics/](../../evidence/20261130_m2-diagnostics/README.md)。
结论：checkpoint 可用于离线分析和 M3 fixture，不适合直接闭环运动；下一步是
benchmark 阈值、M3 契约骨架和新留出集的 v2 训练。

## 10. v2 预注册（2026-11-30）

阈值依据已由操作员确认（任务几何推导）。预注册文件：

- [EVAL-v2.md](EVAL-v2.md)：新增 `action_mae_first_step`（chunk step 0），
  v1 的 50 步均值保留为信息性指标。
- [suites/m2-action-error-v2.yaml](suites/m2-action-error-v2.yaml)：L4 /
  recorded，阈值 `action_mae_first_step` 均值 ≤ 1° =
  0.017453292519943295 rad。

推导：槽位 0.12 m × 0.10 m（`merchandise_organizing` design declaration），
假设商品 footprint ≤ 槽位 80%、短边每侧 ≥10 mm 余量，放置位姿有效力臂约
0.6 m；10 mm / 0.6 m ≈ 0.95°，取整 1°（0.6 m 处约 10.5 mm）。该推导
**不引用** 2026-11-30 的 0.1680 rad。

约束：

- v2 suite 只用于下一次**新采集**的留出集；`ep_0050` 已使用，不得复用，
  也不得用 v2 回测 `evidence/20261130_m2-formal-train/samples.jsonl`。
- 采集前必须实测槽位、商品包络、底座偏移和有效力臂；若力臂 >0.6 m 或
  单侧余量 <10 mm，必须在采集前新建 v3 并收紧阈值。
- 采集需要单独的 per-session 操作员授权；本仓库不触发采集或运动。
- 只有 benchmark report 为 `pass` 才能关闭 M2。
