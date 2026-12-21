# jcheng-learning

**简体中文** | [English](README.md)

> 状态：**实验性**，2026-12-17。版本 0.3.0 release candidate，pin
> `jcheng-interfaces` v0.5.0。已安装包版本有意落后于仓库 `VERSION`，并在
> `release-policy.yaml` 中声明为包源、而非仓库版本源。
> M1 离线数据基础设施已完成；正式 M2 训练产出了带哈希的 SmolVLA checkpoint、
> 权重逐位相同的 seed-0 可复现重跑，以及留出集 teacher-forced 评估。正式
> benchmark 门禁为 `inconclusive`（suite 无阈值），因此不作策略质量声明。
> 2026-12-19 的勘误更正了 M2 数据集来源：旧 `own-real-piper_x-20261129-000004`
> 的 `truth_source=bus_read` 声明不构成独立测量（`measurements.jsonl` 复制了状态）；
> 旧权重与指标保留。见 [docs/ERRATA.md](docs/ERRATA.md)。
> 旧 JCR-MMR-002 双臂语料（A17）现可通过语义名导入器（`jcr-mmr-002`，16 维）导入；
> JCR-MMR-002 JSON-line 事件流适配器（D15）接在 canonical event-stream 消费端之后；
> 观测绑定的 refill envelope（R8b）把提案绑定到 observation generation。三者
> 均为离线能力，不接触机器人。
> `piper_x` profile 为 1.1.0，采用固件命令包络与 2026-11-30 顶视/腕部标定 id。
> M3 的 ROS-free 核心、`SkillIntent` 映射、Jazzy 意图节点与单帧运行时适配器
> 烟测已完成：节点在域 42 发布有界意图，不持租约；system intake 与域 42 观测
> 中继已分别在本仓库之外的 system（mock/本机）与 perception（中继）落地，但
> 尚未在单元上部署，节点相机 key 仍是占位名。
> 仍然没有策略文件、没有设备访问、没有运动权限。
> 自 2026-12-05 起，JCR-MMR-002 封存事件路径被吸收为纯模块：事件 → 16 维生态顺序
> （`L7, LG, R7, RG`）、episode 投影、转换预检、带重试记录的原生写入器与可选
> 媒体校验附加、持久事件日志（先 fsync 后 ACK、崩溃尾修复、COMPLETE/
> INCOMPLETE 清单）、token 媒体网关抓取器、纯策略 I/O 适配器与只读
> checkpoint 校验。Phase A 实时运行时骨架（`JCR-MMR-002VlaController`）仅对**假**
> bridge 验证；Phase B dry-run 使用真实 C++ bridge 的 fake backend，无硬件。
> 录制会话门禁加入 `(episode_id, consumer_token)` 身份、未 ACK episode 阻塞与
> 缓冲满 fail-closed。`lerobot` extra 固定上游 0.7.1（git `712d75a8`）。评估
> 指标改为显式单位（关节 rad、夹爪 m）并带逐帧逐维证据。可选 `annot` extra
> 加入 JCR-MMR-002 离线瓶子标注与数据集 QA（QA v2：带时间窗的歧义判定与腕部中心裁剪
> 兜底）；1015 全量运行记录在仓库外，HXE E02–E17 实验证据记录在
> `runs/historical-experience-utilization/`。
> 自 2026-12-08 起，KIC 历史数据工作按已验证的录制器映射重建 1127-20，审计 10 个
> 可访问的 PiPER X 数据集，并发布仓库内规范运动学契约候选与图像级去重谱系。
> 自 2026-12-10 起，离线批量数据质检（`jcheng-dataset qc plan|decide`、
> `--qc-selection`）为 LeRobot 导出提供经审核的 episode 子集门禁。自 2026-12-15
> 起，LeRobot 导入保留源行、精确视频 PTS 与测量来源信息，own-real PiPER 导入
> 要求固定 session 映射并校验其谱系。
> 这些离线路径不构成策略质量、硬件或运动声明。
> 本文为英文主文档的中文对照；如有歧义，以英文版为准。

`jcheng-learning` 是 JCHENG 生态的 L3 学习能力。职责是把录制的机器人 episode
变成版本化数据集，离线训练和评估策略，并且只在 M3 才向系统层发布技能**意图**。
它不驱动设备、不重建运动、不绕过 `jcheng-system`。

## 进展（截至 2026-12-17）

2026-12-16 同步之后唯一的提交是 PiPER 导入与训练证据的文档同步（[#80](https://github.com/JCHENG-Robotics/jcheng-learning/pull/80)，2026-12-17）。它记录了来自 [#78](https://github.com/JCHENG-Robotics/jcheng-learning/pull/78) 的同平台离线 PiPER 重导：179 个历史片段，保留 115,989 行源数据并找回 4,345 行；同一主机上的独立读取器比对了 231,978 对 RGB 与 4,836 个相机重复标记。正式训练准入仍待独立评审、标定绑定和动作确认。没有代码、数据集导出或策略结果变化；物理时钟同步、标定与执行仍未验证。仓库门禁于 2026-12-17 本地重跑：**477 passed，16 skipped**（缺少可选 `lerobot`/`av`/`sklearn` extra）。

## 历史数据离线复核（2026-12-15）

**PiPER 数据离线复核。** [Learning #78](https://github.com/JCHENG-Robotics/jcheng-learning/pull/78) 记录了在同一平台离线重导 179 个历史片段，保留 115,989 行源数据，找回 4,345 行。正式训练准入仍待独立评审、标定绑定和动作确认。

## LeRobot 导入来源与 PiPER session 映射（2026-12-15）

- **源行与来源保留（[#78](https://github.com/JCHENG-Robotics/jcheng-learning/pull/78)）。**
  own-real PiPER 与旧双臂 LeRobot 导入在单个或全部相机图像重复时仍保留选中的
  源行，并按相机标注重复图像。每条映射行记录源索引与原生索引、精确视频 PTS、
  时序以及源绑定的变换历史。状态派生记录对训练保持**未验证**；复制的总线证据
  与自比较被排除在独立测量证据之外，损坏的来源信息会被处理，旧文件保留，
  视频解码器在文件切换时有界。见 [docs/LEROBOT-ROW-MAPPING.md](docs/LEROBOT-ROW-MAPPING.md)。
- **固定 PiPER session 映射（[#79](https://github.com/JCHENG-Robotics/jcheng-learning/pull/79)）。**
  own-real PiPER 导入现要求单独固定的 session 文档
  （`jcheng.piper.session-mapping.v1`），通过 `--session-mapping` 与
  `--mapping-sha256` 传入；通用范围表与宽松夹爪覆盖不再接受。该文档绑定源数据集
  与文件摘要、每会话证据与依据（`runtime_snapshot` 或
  `offline_reconstruction`），以及分别推导的 leader/follower 映射（关节顺序、
  单位、角度范围、夹爪行程、符号与偏移）。DQ-P02 重新校验固定哈希、会话链接与
  标定；仅有哈希不构成独立审核。见 [docs/DATA.md](docs/DATA.md)。
- **范围。** 这些是离线工具与校验变更。未为训练重新导出数据集，也未改变任何策略
  结果；物理标定、执行、独立测量、物理时序与训练批准仍未验证。仓库门禁：
  **477 passed, 16 skipped**（2026-12-16 本地运行；缺少可选
  `lerobot`/`av`/`sklearn` extra）。

## PiPER X 历史运动学（KIC G1–G1.2，2026-12-08）

[Learning audit](https://github.com/JCHENG-Robotics/jcheng-learning/pull/73) 重建
`1127-20` 并审计历史语料：25,541 / 25,541 个原生状态按序匹配参考原始序列，0 个
未匹配，最大残差 0.0；586 个被跳过的原始帧是已记录的图像去重（492 帧状态重复、
94 帧状态唯一），不是映射错误。已验证参考映射 `RANGE_M100_100` → 标定角度 →
弧度在 5 位小数下复现 26,033 / 26,127 个状态（99.64%）。`1127-20` 在该臂映射下
有效（9,600 / 9,600 帧，0 个固件越界，63 帧超出更窄的 URDF J4 限位），但仍为
**INFERRED** 而非已验证，因为没有录制器清单或标定文件。10 个可访问的 PiPER X
数据集已带显式语义状态入册。`docs/KIC-CANONICAL-KINEMATIC-CONTRACT.md` 中的规范
运动学 Schema 是**仓库内候选**，不是已发布的跨仓库接口；各限位层保持分离，J4
模型拟合偏移不属于该契约。图像级谱系复现 26,127 原始帧 → 25,541 保留帧与 51/51
个 episode 计数。物理标定、夹爪方向真值与独立 6 维观测仍未验证；不作硬件或运动
声明。

## 历史观测回放（2026-12-07）

[离线批量回放](evidence/20261206_dtc/batch_replay.json)覆盖全部 51 个获授权的历史回合（25,541 帧）。[数据采集清单](docs/data-collection-inventory.v1.json)记录数据来源和可用性。

## 离线批量数据质检（2026-12-10）

`jcheng-dataset qc plan` 确定性地抽样原生数据集，`qc decide` 按预先声明的失败
百分比评估审核者的 pass/fail 记录，`convert --qc-selection` 在导出前重新校验决定，
只导出审核通过的样本。决定状态为 `approved`、`rejected` 或 `pending_reviews`，
退出码 `0`/`1`/`4`。审核者代号为自报；质检路径本地离线，不验证物理采集。见
[docs/DATASET-QC.md](docs/DATASET-QC.md)。

## 范围与边界

| 项 | 本仓库 |
|---|---|
| 层级 | L3 能力（`capability.yaml`） |
| 输入 | 操作员导出的 episode、公开 LeRobot v3 数据集、确定性合成数据 |
| 输出 | 不可变原生数据集（`jcheng.dataset.v1`）、质量报告、LeRobot v3 导出；M2 起还有模型产物 |
| 运动权限 | v0.2.0 无（`safety.class: offline`，运行时面为空）；M3 仅通过契约先行 PR 在域 42 上加入技能意图 |
| 硬件访问 | `none` |
| 自有设备 | 无 |
| 禁止 | 设备访问、厂商话题、`/cmd_vel`、`/move_action`、`ExecuteMotion`、伪造传感器数据、数据集或模型权重入库 |

系统层是唯一运动起点；感知层是唯一 advisory 目标来源。学习策略可以提出动作，
但系统层会先应用控制租约、deadman、限位和停止锁存，之后才可能运动。

## M1 能力（v0.2.0）

- **数据契约**：`jcheng.dataset.v1` / `jcheng.episode.v1` /
  `jcheng.provenance.v1`；不可变 `dataset_id`、`SHA256SUMS`、每流时间戳、
  commanded/measured 分离、`source_class`（`synthetic / simulation /
  public-real / own-real`）。
- **机器人 profile**：ArmPi Ultra、Gate-2、Piper X、SO-101（仅导入），
  以及 PushT 2D 和探针 fixture。profile 是数据，不是代码分支。
- **校验器**：`DQ-*` 覆盖布局、哈希、时间、关节顺序、维度、单位、夹爪约定、
  限位、NaN/Inf、图像和 provenance；从不自动修复。
- **动作空间映射**：`action_map.py` 的逐维显式仿射规则，包含 ArmPi raw
  `r_joint` → canonical 夹爪映射；不隐式换序或换单位。
- **适配器**：只读 LeRobot v3 读取器（pyarrow，不需要 torch）、公开数据导入器、
  调用官方 `LeRobotDataset.create/add_frame/save_episode/finalize` 的导出器。
- **CLI**：`jcheng-dataset synth|inspect|validate|stats|report|import|convert|hash`，
  退出码固定为 `0/1/2/3/4`。
- **确定性合成数据**：相同 seed、固定 `created_at`、锁定依赖 → 相同
  `root_sha256`。

设计与冻结的数据契约见 [docs/m1/](docs/m1/00-INDEX.md)。M1 证据见
[evidence/20261126_m1/](evidence/20261126_m1/README.md)。

## M2 状态（2026-11-30；来源已于 2026-12-19 更正）

> **勘误（2026-12-19，审计 F2-0004）。** 本节原来的 `truth_source=bus_read`
> 声明被夸大。`docs/KIC-HISTORICAL-DATA-AUDIT.md` 记录
> `measurements.jsonl` 是 `observation.state` 的副本，零重建误差属于自比较，
> 不是独立测量。该旧数据集不具备独立测量资格；当前校验报告 `DQ-P07`
> inconclusive，正式 M2 准入会拒绝它。旧权重、指标、日志与原始证据均保留，
> 仍归属于该旧数据集。见 [docs/ERRATA.md](docs/ERRATA.md)。

- **数据集**：`own-real-piper_x-20261129-000004`（51 集 / 25,541 帧）通过了
  结构性质量检查（0 errors / 0 warnings），但其声明的 `truth_source=bus_read`
  不是独立证据：审计发现 `measurements.jsonl` 复制了状态向量。它是旧复制状态
  数据集，不是独立测量数据集。
- **训练**：历史正式运行（在该旧数据集上）使用 50 个训练集 episode /
  25,153 帧，冻结留出 `ep_0050` / 388 帧；8000 micro-batches、1000 次
  optimizer 更新（grad-accum 8）、seed 0，在 6 GB RTX 3060 上完成。checkpoint
  `008000` 有哈希，权重存放在仓库外。
- **可复现性**：seed-0 重跑得到相同的 train-record 结构与参数；权重与
  processor 文件逐位相同（只有 `train_config.json` 因输出路径/时间不同）。
- **评估**：留出 388 帧的 teacher-forced 误差（旧数据集）：`action_mae`
  0.1680 rad、`action_rmse` 0.2557 rad（p95 MAE 0.5563 rad）。
- **Benchmark**：`jcheng-benchmark` 运行 `m2-action-error-v1`，结果为
  `inconclusive`（exit 2），因为冻结 suite 没有阈值。策略质量未验证，
  M2 不以质量通过关闭。
- **下一门禁（已预注册）**：`m2-action-error-v2` 以首步（chunk step 0）
  动作 MAE ≤1°（0.017453 rad）作为下一次留出集的门禁，依据声明的槽位
  几何推导；不适用于 2026-11-30 的样本，需要重新采集并运行 benchmark。

见 [evidence/20261130_m2-acceptance/](evidence/20261130_m2-acceptance/README.md)。

## M3 与回归状态

- **M3 ROS-free 推理核心（L1，2026-11-30）。** `jcheng_learning.inference` 是
  fail-closed 提案路径（固定产物校验、观测新鲜度/实测真值要求、限速、关节/
  夹爪边界、逐步 guard），32 项测试；不启动节点、不发布、不持有租约、不加载
  模型。
- **M3 Jazzy 意图节点与 mock 闭环（L1/L2，2026-11-30）。** 薄 Jazzy 节点在
  域 42 发布 `/jcheng/intent/skill`（7 个 ROS 测试，含执行器并发用例）；运行时
  adapter smoke 加载正式 checkpoint；首个 mock 闭环（sim plant → system
  `SkillIntake`）把 16 个 intent 变成 85 个有界 `JOINT_STEP`，全部
  `COMPLETED`，无 stale 观测拒绝，节点干净退出。仅集成证据，不是策略质量、
  闭环控制或硬件声明。见 [docs/m3/01-NODE.md](docs/m3/01-NODE.md) 与
  [evidence/20261130_m3-closed-loop/](evidence/20261130_m3-closed-loop/README.md)。
- **回归基线（2026-11-27）。** 隔离的 Python 3.12 venv（`uv sync --frozen
  --extra test`）通过 68 项测试与仓库门禁；宿主解释器没有项目依赖。仅 L1，
  不是 ROS、仿真或硬件验证。见
  [docs/REGRESSION-20261127.md](docs/REGRESSION-20261127.md)。
- **M2.0 排练（L1，已被上面的正式运行取代）。** `jcheng-train`/`jcheng-eval`
  与 policy card、batch-8 包络、多种子扫描与梯度累积排练均已记录；无策略
  质量结论。

## 仓库布局

```text
jcheng-learning/
├── pyproject.toml                 # 包、console script、extra、pytest 配置
├── uv.lock                        # core/test/video/lerobot 的锁定解析
├── capability.yaml                # 准入清单（offline，hardware_access: none）
├── src/jcheng_learning/
│   ├── cli.py                     # jcheng-dataset
│   ├── native/                    # 原生读写、录制会话门禁
│   ├── lerobot/                   # v3 读取/导入/导出、JCR-MMR-002 转换/日志/媒体/策略 I/O/运行时
│   ├── inference/                 # fail-closed 核心、JCR-MMR-002 checkpoint/loader、metrics
│   ├── validate/                  # DQ-* 引擎与报告
│   ├── annot/                     # 可选 JCR-MMR-002 离线标注 + QA（annot extra）
│   ├── profiles/                  # robot-adapter.yaml + registry
│   └── schemas/                   # JSON Schema
├── tests/                         # 单元、CLI、原生、LeRobot 读取/导入测试
├── docs/
│   ├── ARCHITECTURE.md            # 数据、训练、推理平面
│   ├── DATA.md                    # 数据集布局、provenance、完整性规则
│   ├── INTEGRATION.md             # 准入、租约、失败语义
│   ├── m1/                        # M1 中文设计包
│   └── m2/                        # M2 计划与冻结评测协议
├── evidence/20261126_scaffold/    # M0 证据
├── evidence/20261126_m1/          # M1 离线证据
├── evidence/20261130_m2-formal-train/ # 正式 M2 训练证据
├── evidence/20261130_m2-acceptance/   # M2 验收记录
├── VERSION / CHANGELOG.md / ACCEPTANCE.md / ROADMAP.md
└── LICENSE-REVIEW.md
```

## 环境要求

- Python 3.12 与 `uv` 0.13.x（锁定环境）。
- 核心依赖：`PyYAML`、`pyarrow`、`numpy`、`Pillow`、`jsonschema`、
  `huggingface_hub`。核心路径不需要 ROS、torch 或 GPU。
- 可选 `video` extra：`av==15.1.0`，用于 AV1/MP4 解码。
- 可选 `lerobot` extra：`lerobot[dataset] @ git+https://github.com/huggingface/lerobot@712d75a8ae62b1ddb9219992ad10c118241eb13a`
  （上游 0.7.1，B3 fork 的基线；PyPI 没有 0.7.1 发布），用于官方写入器和兼容性
  oracle；它会拉 torch，核心 CI 不安装。
- 数据集和模型产物存放在仓库外。权重放 `/opt/jcheng/models/`；录制和数据集
  永不进 git。

## 快速开始

```bash
# 核心环境（无 torch）
uv sync --frozen --extra test

# 生成并校验确定性合成数据集
uv run jcheng-dataset synth --profile armpi_ultra --out /tmp/jcheng-m1 \
  --episodes 2 --frames 8 --fps 10 --seed 0 --image-size 64x48
uv run jcheng-dataset validate /tmp/jcheng-m1/synthetic-armpi_ultra-00000000

# 测试与门禁
uv run --frozen --extra test python -m pytest -q
bash scripts/check_repo_gate.sh
```

LeRobot 导出需要可选 extra：

```bash
uv sync --frozen --extra lerobot --extra video
uv run --extra lerobot jcheng-dataset convert /tmp/jcheng-m1/synthetic-armpi_ultra-00000000 \
  --to lerobot --out /tmp/jcheng-m1-export --mode images
```

按 episode id 导出子集（未知、重复或空选择会被拒绝）：
`jcheng-dataset convert ... --episodes ep_0000,ep_0001`。

需要审核的子集可用 `jcheng-dataset qc plan` 对原生数据集抽样，逐条记录本地审核后运行
`jcheng-dataset qc decide`。将通过判定的文件交给
`jcheng-dataset convert ... --qc-selection decision.json`，即可导出审核通过的样本。
[离线数据集质检](docs/DATASET-QC.md)

正式 M2 使用预注册配置，并拒绝不匹配的数据集。训练 venv 请放在仓库外，
避免仓库门禁扫描已安装的包：

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.cache/jcheng-learning/venv"
uv sync --frozen --extra test --extra lerobot --extra video --extra training

# 校验配置、dataset id、root hash 与冻结划分；不跑 GPU、不导出
uv run jcheng-train formal \
  --config configs/m2/piper-x-own-real-v1.yaml \
  --dataset-root <native-dataset-root> --dry-run

# 导出训练/留出集并训练（操作员运行，预算显式）
uv run jcheng-train formal \
  --config configs/m2/piper-x-own-real-v1.yaml \
  --dataset-root <native-dataset-root> \
  --work-dir <lerobot-export-dir> --out <artifact-dir>
```

正式入口会拒绝错误的 `dataset_id`、root hash、profile 或 source class，拒绝
重叠或含未知 episode 的划分、own-real 中非 `measured` 或
`truth_source=bus_read` 的状态、导入/复制状态来源，以及缺少独立测量证据的
episode。对 `truth_source=bus_read`，每集必须有有效 `measurements.jsonl`
记录（非状态来源、`independent` 不为 false、有限 `positions_rad` 且覆盖
episode 时段）；满足证据的真实独立对照样本会被准入，而状态派生记录与旧复制
状态导入会被拒绝。train record 记录配置哈希、冻结划分、两份导出和 checkpoint
哈希。排练运行仍然可用：`jcheng-train rehearsal --train <lerobot-root> --out <dir>`。

操作员运行的兼容性套件在 [compat/](compat/README.md)。

## 验证状态

| 声明 | 状态 | 证据 |
|---|---|---|
| 仓库门禁与单元测试通过 | Verified（L0/L1，2026-12-17） | `bash scripts/check_repo_gate.sh`：477 passed / 16 skipped；门禁通过 |
| JCR-MMR-002 封存事件转换（16 维生态顺序、投影、预检、写入/重试、媒体校验） | Verified（L1，2026-12-05） | `lerobot/jcr-mmr-002_{events,projection,conversion,writer,media}.py`；`docs/JCR-MMR-002-EVENTS.md` |
| JCR-MMR-002 持久事件日志 | Verified（L1，2026-12-05） | `lerobot/jcr-mmr-002_journal.py`；先 fsync 后 ACK、尾修复、清单；`docs/JCR-MMR-002-EVENT-STREAM.md` |
| token 媒体网关抓取器 | Verified（L1，2026-12-04） | `lerobot/jcr-mmr-002_media_gateway.py`；未连接真实网关 |
| 纯策略 I/O 适配器与 checkpoint 元数据校验 | Verified（L1，2026-12-05） | `lerobot/jcr-mmr-002_policy.py`；`inference/jcr-mmr-002_checkpoint.py` |
| Phase A JCR-MMR-002 实时运行时 | Verified（L1，仅假 bridge，2026-12-05） | `lerobot/jcr-mmr-002_runtime.py`；`docs/JCR-MMR-002-LIVE-RUNTIME.md`；无真实 bridge 或运动 |
| 录制会话门禁 | Verified（L1，2026-12-04） | `native/session.py`；14 项测试；`docs/RECORDING-SEMANTICS.md` |
| 单位一致的评估指标 | Verified（L1，2026-12-05） | `evaluate.py`；关节 rad、夹爪 m、逐帧逐维证据 |
| LeRobot 0.7.1 固定 | Verified（L0，2026-12-04） | `pyproject.toml` git `712d75a8`；`uv.lock` |
| 隔离环境回归基线 | Verified（L1，2026-11-27） | [docs/REGRESSION-20261127.md](docs/REGRESSION-20261127.md)；68 项测试，门禁通过 |
| 契约 pin `jcheng-interfaces` `>=0.5,<0.6` | Verified（L0，2026-11-30） | `capability.yaml`；`tests/test_contract.py` |
| M3 ROS-free 推理核心 | Verified（L1，2026-11-30） | 32 项测试；无话题、DDS、租约或模型加载；[docs/m3/00-PLAN.md](docs/m3/00-PLAN.md) |
| M3 SkillIntent 映射（契约 body） | Verified（L1，2026-11-30） | 18 项测试；把核心提案映射到已合并的 `SkillIntent` body；[docs/m3/01-NODE.md](docs/m3/01-NODE.md) |
| M3 Jazzy 意图节点 | Verified（L1，2026-11-30） | `ros-jazzy` CI：7 个节点测试（含执行器并发）；发布 `/jcheng/intent/skill`，不持租约、无硬件；消费者见 L2 行；[docs/m3/01-NODE.md](docs/m3/01-NODE.md) |
| M3 运行时 adapter smoke（正式 checkpoint） | Verified（L1，2026-11-30） | frame 0：`(50, 7)`、MAE 0.0628 rad；单帧，不是评测；[evidence/20261130_m3-adapter-smoke/](evidence/20261130_m3-adapter-smoke/README.md) |
| M3 mock 闭环（intent → system intake） | Verified（L2，2026-11-30） | sim plant + 正式 checkpoint + `ep_0050` 帧：16 个 intent → 85 个 `JOINT_STEP`，全部 `COMPLETED`，0 个 stale 拒绝，节点干净退出；仅 mock，不是策略质量或硬件声明；[evidence/20261130_m3-closed-loop/](evidence/20261130_m3-closed-loop/README.md) |
| M0 scaffold 与准入清单 | Verified（L0/L1，2026-11-26） | `evidence/20261126_scaffold/`；CI run 45733617970 |
| 原生数据集 schema、校验器与 CLI | Verified（L1，2026-11-26） | `evidence/20261126_m1/`；M1 验收时 65 个测试（2026-12-16 为 477 passed / 16 skipped） |
| KIC PiPER 录制器语义与 1127-20 重建 | Verified（L1，2026-12-08）：参考映射复现 26,033/26,127 原始状态；1127-20 重建为 INFERRED | `src/jcheng_learning/lerobot/piper_semantics.py`；`tests/test_piper_semantics.py`；`evidence/20261208_kic/` |
| KIC 历史残差与全量数据审计 | Verified（L1，2026-12-08）：25,541/25,541 按序、0 未匹配；10 个数据集入册；1127-20 来源未恢复 | `evidence/20261208_kic/residual_analysis.json`；`historical_dataset_inventory.json`；`docs/KIC-FULL-DATASET-AUDIT.md` |
| KIC 规范运动学契约 | 候选（L1，2026-12-08）：仓库内 Schema 与契约测试；不是已发布接口 | `docs/KIC-CANONICAL-KINEMATIC-CONTRACT.md`；`src/jcheng_learning/kinematics/contract.py`；`tests/test_kinematic_contract.py` |
| KIC 图像级去重谱系 | Verified（L1，2026-12-08）：26,127 原始帧 → 25,541 保留帧，51/51 episode 匹配 | `evidence/20261208_kic_g12/image_dedup_audit.json` |
| 离线批量数据质检（`qc plan/decide`、`--qc-selection`） | Verified（L1，2026-12-10）：确定性抽样、决定状态、导出复验与仅导出选中 episode | `src/jcheng_learning/qc.py`；`tests/test_batch_qc.py`；`tests/test_qc_export.py`；`docs/DATASET-QC.md` |
| LeRobot 行映射与测量来源 | Verified（L1，2026-12-15）：保留源行与重复图像、源/原生索引、精确视频 PTS、变换历史，拒绝复制的总线证据；状态派生记录对训练未验证 | `docs/LEROBOT-ROW-MAPPING.md`；`tests/test_own_real_import.py`；`tests/test_legacy_dualarm_import.py` |
| M2 数据集来源勘误（F2-0004） | 已更正（2026-12-19）：`own-real-piper_x-20261129-000004` 的 `truth_source=bus_read` 被否定（measurements 复制状态）；旧复制状态样本不得合格；真实独立对照样本按证据准入；旧权重/指标/原始数据保留 | [docs/ERRATA.md](docs/ERRATA.md)；`docs/KIC-HISTORICAL-DATA-AUDIT.md`；`src/jcheng_learning/provenance.py`；`src/jcheng_learning/validate/engine.py`；`src/jcheng_learning/formal.py`；`tests/test_own_real_import.py`；`tests/test_validate.py`；`tests/test_m2_formal.py` |
| 固定 PiPER session 映射与谱系 | Verified（L1，2026-12-15）：`jcheng.piper.session-mapping.v1` 与 `--session-mapping`/`--mapping-sha256`；拒绝通用范围表与宽松夹爪覆盖；DQ-P02 复检固定哈希、会话链接与标定 | `docs/DATA.md`；`src/jcheng_learning/lerobot/session_mapping.py`；`tests/test_own_real_import.py` |
| own-real LeRobot v3 导入（视频解码、去重、measurements） | Verified（L1，2026-11-29） | `tests/test_own_real_import.py`；[evidence/20261129_m2-formal-entry/](evidence/20261129_m2-formal-entry/README.md) |
| 正式 M2 配置、冻结划分与 dry-run | Verified（L1，2026-11-29） | `tests/test_m2_formal.py`；`configs/m2/piper-x-own-real-v1.yaml`；[evidence/20261129_m2-formal-entry/](evidence/20261129_m2-formal-entry/README.md) |
| 正式 M2 数据集准入（51 集 own-real） | 已更正（2026-12-19）：仅结构性质量 `pass`（0 errors / 0 warnings）；`truth_source=bus_read` 来源被否定——旧复制状态数据集，不是独立测量 | 质量报告 `evidence/20261129_m2-formal-entry/own-real-piper_x-20261129-000004.quality.json`；[docs/ERRATA.md](docs/ERRATA.md)；`docs/KIC-HISTORICAL-DATA-AUDIT.md` |
| 公开 LeRobot v3 导入与导出 | Verified（L1，2026-11-26） | pusht 206 eps/25,650 frames；SO-101 50 eps/11,939 frames；表格数据 round-trip 完全一致 |
| 确定性合成转换 | Verified（L1，2026-11-26） | 相同 `root_sha256`；图像像素差 0 |
| 17 类异常检测 | Verified（L1，2026-11-26） | `evidence/20261126_m1/anomaly-matrix.json` |
| 正式 M2 离线训练（own-real，8000 微批） | Verified（L1，2026-11-30；来源已由 2026-12-19 更正）：旧复制状态数据集上的历史运行，权重保留 | checkpoint `008000`，`model.safetensors` `sha256:29de9ffe…b25ec4`；[evidence/20261130_m2-formal-train/](evidence/20261130_m2-formal-train/README.md)；[docs/ERRATA.md](docs/ERRATA.md) |
| 留出集 teacher-forced 动作误差（ep_0050，388 帧） | Verified（L1，2026-11-30；旧数据集）：MAE 0.1680 rad / RMSE 0.2557 rad，重跑精确复现；benchmark 无阈值 → `inconclusive` | [evidence/20261130_m2-formal-train/](evidence/20261130_m2-formal-train/README.md)；来源由 [docs/ERRATA.md](docs/ERRATA.md) 更正 |
| M2 训练可复现性（seed-0 重跑） | Verified（L1，2026-11-30） | train-record 结构与参数一致，权重逐位相同；[evidence/20261130_m2-acceptance/](evidence/20261130_m2-acceptance/README.md) |
| 正式 M2 benchmark replay | Inconclusive（L4，2026-11-30）：suite 无阈值；exit 2 | `evidence/20261130_m2-formal-train/benchmark-report.json` |
| M2 benchmark v2 预注册 | Complete（2026-11-30）：首步 ≤1°；需下一次留出集 | `docs/m2/EVAL-v2.md`；`docs/m2/suites/m2-action-error-v2.yaml` |
| shadow rollout 与训练/留出过拟合诊断 | Verified（L1，2026-11-30） | feedback MAE 0.462 rad；chunked 0.065→0.253 rad；train/holdout 0.76；仅诊断，不是验收；[evidence/20261130_m2-diagnostics/](evidence/20261130_m2-diagnostics/README.md) |
| 策略推理意图（运行时） | Partially verified（L2，2026-11-30） | 节点、契约与 mock 闭环已验证；生产域 42 中继与部署 Unverified；[evidence/20261130_m3-closed-loop/](evidence/20261130_m3-closed-loop/README.md) |
| 硬件行为 | Unverified | 无 L5 会话；M1/M2 不接触机器人 |
| KIC 物理标定与 1127-20 来源 | Unverified | `1127-20` 无录制器清单/标定；夹爪方向与 14 维双臂语义仍为推断/未知 |
| JCR-MMR-002 离线标注与数据集 QA（`annot` extra） | Verified（L1，2026-12-05） | QA v2 时间窗歧义、腕部优先判定、中心裁剪兜底；1015 全量 41 OK / 0 flags（固定检测结果） |
| HXE E02–E17 历史经验实验 | 已记录（2026-12-03/04）；仅研究 | `runs/historical-experience-utilization/`；无策略质量或硬件声明 |
| M2.0 排练 harness（不是策略） | Verified（L1，2026-11-26） | `evidence/20261126_m2-rehearsal/`；`evidence/20261126_m2-mve0/` |
| M2 多 seed 稳定性 + suite 提案 | Verified（L1，2026-11-26） | `evidence/20261126_m2-sweep/`；`docs/m2/BENCHMARK-PROPOSAL.md` |

完整报告：[ACCEPTANCE.md](ACCEPTANCE.md)。

## 相关仓库

- [`jcheng-interfaces`](https://github.com/JCHENG-Robotics/jcheng-interfaces) — 契约源与哈希。
- [`jcheng-system`](https://github.com/JCHENG-Robotics/jcheng-system) — 特权运行时；运动与硬件访问的唯一所有者。
- [`jcheng-perception`](https://github.com/JCHENG-Robotics/jcheng-perception) — M3 起消费的 advisory 感知目标。
- [`jcheng-simulation`](https://github.com/JCHENG-Robotics/jcheng-simulation) — 仿真 plant 与机器人目录参考。
- [`jcheng-teleop`](https://github.com/JCHENG-Robotics/jcheng-teleop) — 未来 episode 生产者。
- [`jcheng-benchmark`](https://github.com/JCHENG-Robotics/jcheng-benchmark) — M2 起的独立评测。
- [`jcheng-ops`](https://github.com/JCHENG-Robotics/jcheng-ops) — 无人值守健康与看门狗。
- [`.github`](https://github.com/JCHENG-Robotics/.github) — 生态路线图、变更日志、验收与仓库分类。

## 许可证

第三方与版权评审未完成；尚未添加 `LICENSE` 文件。数据集和模型产物有各自的
许可证，不受本仓库最终许可证覆盖。见 [LICENSE-REVIEW.md](LICENSE-REVIEW.md)。
