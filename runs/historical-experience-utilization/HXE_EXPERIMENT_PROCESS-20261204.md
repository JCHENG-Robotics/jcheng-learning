# HXE 实验全过程记录（E01 → E17）

> 日期：2026-12-03 至 2026-12-04
> 范围：JCHENG Robotics / `jcheng-learning`，JCR-MMR-002 历史经验挖掘（HXE）
> 性质：离线实验。没有机器人运动、没有 DDS 硬件链路、没有外部上传。
> 数据边界：JCR-MMR-002 的 `state` 是命令缓存（command cache），标签是任务字符串，
> 不是实测成功。原始数据、图像、crop、mask、模型权重都在仓库外。

---

## 1. 起点：E01 的负结论

HXE-20261203（E01）回答“视觉对商品识别/动作有没有用”，结果是：

| 项目 | E01 结果 |
|---|---|
| 会话内商品 identity | normal 0.557 vs shuffled/majority 0.178 |
| 跨会话 identity（0826 → 0902） | 0.133，等于多数类 |
| 动作 h8（下一个 8 步） | vision 0.1206 vs no-vision 0.0666 vs history 0.0787 |
| shuffled-vision 对照 | 0.1266；把测试图像打乱也不掉点 |

E01 的结论是：**视觉只在同一采集会话内帮助识别商品；跨会话迁移未证实；
动作控制没有增益。**

但这个结论有三个可审计的缺陷，成为后续 E02–E17 的起点：

1. **输入视图错了**：E01 用前视全帧。0826/0902 的前视一帧里同时有 Sprite、
   Coke、水瓶；标签只说明“这一集抓哪件”，全帧模型学到的是货架布局/手臂位置。
2. **用错手腕**：0826/0902 的每一集都只驱动**右手夹爪**（左夹爪 range 0.0，
   右夹爪 ~1.0）；E01 的动作模型用了 `wrist_left`，即非抓取手。
3. **跨会话类别先验错了**：0902 前 20 集里 Coke 占 50%，E01 报的 0.133 是
   0826 训练集多数类，不是跨会话测试集的多数类。

所以 E02–E17 不是“继续调模型”，而是**先把视图、标签和评价协议修对**，再
分别回答 identity、action 和 detector 三个问题。

---

## 2. 方法演进总览

| 阶段 | 问题 | 主要做法 | 结论 |
|---|---|---|---|
| E02 | 换对视图后 identity 是否成立 | 主动右手腕、近抓取 50–90%、冻结 ResNet18 | 跨会话 0.847；前视 0.167 |
| E03 | 方向性 + 动作是否有增益 | LOSO 双向 + state-ambiguous 子集 | forward 0.852 / reverse 0.617；动作无增益 |
| E04 | 反向失败是遮挡还是域偏移 | 颜色可见性审计 + 反向校准 | 不是遮挡；1-shot 0.952 / 5-shot 0.986 |
| E05 | 哪种 crop 最好 | 6 个固定 crop 网格 | centre50：reverse 0.984 / forward 0.890 |
| E06 | 第三个 session 怎么采 | 采集/校准协议 + 离线 checker | 协议 ready；执行需授权 |
| E07 | 任务专用 detector 是否可行 | YOLOv8n + 伪标签 3 类 | BE WTR 失败（0.00/0.16），拒绝 |
| E08 | Qwen+SAM3 能否帮忙 | Orin 上的 SAM3+Qwen 顾问 probe | Coke/Sprite 好；BE WTR 提示词敏感 |
| E09 | 能不能给 BE WTR 打标签 | 分离 sam_prompt / judge_query | 25/40 accepted（62.5%） |
| E10 | gate 0.7 + fallback + 重训 | 51/60 accepted（85%）；25 框重训 | detector 0.671，BE WTR 0.19 |
| E11 | 扩到 8 帧/集是否够 | 140/200 accepted；140 框重训 | 0.611 / BE WTR 0.21，Coke 0.76，拒绝 |
| E12 | 伪标签不够，导出人工修正 | 140 框导出 YOLO/COCO | 17 标签框/101 整瓶框，需人工修正 |
| E13 | 参考图 + DINO 是否可行 | DINOv2 ViT-S 参考 gallery | 0.875 / 0.952（2 refs/类） |
| E14 | 先识别瓶子是否有用 | SAM3 `bottle` top-1 crop | 0.770 / 0.435，比 centre50 差 |
| E15 | top-K + 目标选择 | top-5 + centre-IoU | 0.915 / 0.837 |
| E16 | Qwen 验证是否有用 | top1/top2 + p_yes 0.8 | 弃权门：accepted 94%/83%，coverage 83%/80% |
| E17 | BE WTR fallback | unknown 帧用透明瓶 prompt 重判 | 0.931/0.840，收益很小，一个误收 |

---

## 3. 逐阶段记录

### E02 — 主动手腕 + 冻结特征

**问题**：把 E01 的前视全帧换成主动右手腕近抓取视图，跨会话 identity 是否成立？

**做法**：

- 0826 训练（97 eps / 776 frames），0902 平衡 holdout（21 eps/类，504 frames）。
- 主动右手腕，8 帧/集，50–90% 近抓取窗口，224×224。
- 冻结 ImageNet ResNet18 + balanced logistic regression；E01 风格 scratch CNN 对照。
- 前视全帧作为 control。

**结果**：

| 条件（0826 → 0902） | macro-F1 | 说明 |
|---|---:|---|
| 前视全帧 + ResNet18 | 0.167 | 等于平衡多数类；498/504 帧预测 BE WTR |
| **右手腕 + ResNet18 linear** | **0.847** | 95% CI 0.807–0.880 |
| 右手腕 + prototype | 0.889 | BE WTR/Coke/Sprite recall 0.98/0.85/0.84 |
| 右手腕 + scratch CNN | 0.788–0.847 | 视图是主因，预训练有小幅增益 |
| 手腕 + 前视拼接 | 0.215 | 前视特征反而破坏手腕信号 |

**决定**：E01 的跨会话失败主要是**视图/协议缺陷**，不是视觉上限。采纳
active wrist；拒绝 full front frame。

**证据**：`HXE-E02-20261203/`，commit `ebdc93f`。

---

### E03 — 双向 LOSO + 动作子集

**问题**：E02 的 0.847 是否双向成立？视觉在 state 最不确定的样本上是否有动作增益？

**做法**：

- LOSO：0826 ↔ 0902 双向；0818 只有 2 类，只作诊断。
- 动作：0826 训练 → 0902 测试，10 帧/集，当前 16-D state、过去 10 动作、
  未来 8 动作；state/history/wrist+state/wrist+state+history/front/shuffled。
- “ambiguous” 定义为 state-only 模型 h8 误差最高四分位（158/630）。

**结果**：

- 0826 → 0902：0.852；0902 → 0826：0.617（Sprite recall 0.36–0.48）。
- 0818 2 类诊断：0.882，但无 BE WTR 且手腕视图会遮挡，排除出 3 类结论。
- 动作 ambiguous h8：state 0.110、history 0.117、wrist+state 0.238、
  wrist+state+history 0.181；Ridge：state 0.083、history **0.033**、
  wrist+state 0.119、wrist+history 0.068。
- shuffled vision 不比正常 vision 差 → 模型没有用图像内容。
- JCR-MMR-002 没有近同状态跨类样本（10 分位距离 1.037），无法回答强 counterfactual。

**决定**：identity 是**方向性**的，不是对称 zero-shot；动作不要继续 scale ACT，
下一步必须闭环或设计 state-counterfactual 数据集。

**过程事故**：E03 action cache 通过 symlink 覆盖了 E02 identity cache；第一轮
LOSO 结果无效，重建 identity cache 后重跑。由此形成规则：**不要 symlink
identity/action cache 到同一目录**。

**证据**：`HXE-E03-20261203/`，commit `6ee01fd`。

---

### E04 — 可见性审计 + 反向校准

**问题**：反向 0.617 是不是因为手表视图被遮挡？

**做法**：

- 颜色代理审计：Sprite 绿、Coke 红；BE WTR 不审颜色；50–90% 手腕帧。
- 反向校准：0902 训练 + 0818 target-visible 数据；1/5-shot 0826 校准。
- 特征质心相似度诊断。

**结果**：

- 0826 Sprite **40/40 clean**（visible 1.0，wrong-dominant 0）；反向失败不是遮挡。
- 0818 Coke 14/54 flagged；ep2 标签 Coca-Cola，但目标红 0.006 vs 前景绿 0.223，
  8/8 帧被前景 Sprite 主导 → 0818 排除出 3 类。
- 0902 Coke 8/42 有红/绿混合视图，但目标仍在。
- 反向：0902 all 0.617；balanced 0.698；**0902 balanced + target-visible 0818 = 0.945**。
- 1-shot 0.952；5-shot 0.986。
- 质心：0826 Sprite vs 0902 BE WTR 0.870 > 0826 Sprite vs 0902 Sprite 0.864，
  说明反向混淆是 session/appearance shift。

**决定**：反向失败不是遮挡；1–5 shot 校准是可用配方；0818 只能作 2 类诊断。

**证据**：`HXE-E04-20261203/`，commits `3e714b9` / `4557b10` / `3580e07`。

---

### E05 — crop 网格

**问题**：centre70 是不是最好？更紧的 centre 或 gripper-centred crop 是否更好？

**做法**：6 个固定、label-free crop：full、centre70、centre50、bottom70、bottom55、
top70；同样 reverse/forward/1–5 shot。

**结果**：

| crop | reverse 0902→0826 | forward 0826→0902 | 1-shot | 5-shot |
|---|---:|---:|---:|---:|
| full | 0.698 | 0.852 | 0.952 | 0.986 |
| centre70 | 0.837 | 0.868 | 0.972 | 0.998 |
| **centre50** | **0.984** | **0.890** | **0.997** | **1.000** |
| bottom70 | 0.591 | 0.867 | 0.975 | 0.998 |
| bottom55 | 0.674 | 0.841 | 0.948 | 0.992 |
| top70 | 0.665 | 0.859 | 0.915 | 0.983 |

**决定**：采纳 centre50。更紧的中心 crop 保留印刷标签/logo，identity 信号最强；
bottom/gripper 几何 crop 反而切掉标签。注意 centre50 是 **label-centric**，
对无标签/遮挡商品不保证。

**证据**：`HXE-E05-20261203/`，commit `2c15cfc`。

---

### E06 — 第三个 3 类 session 协议

**问题**：如何打破 0826/0902 的“session pair”依赖？

**做法**：只写协议和工具，不采集、不动机器人。

- 3 SKU、60 eps/类、5 校准/类、10/类 distractor、5/类 occlusion。
- 相机 front + wrist_right + wrist_left，16-D state/action。
- 离线 checker 验证类别/相机/帧数。

**结果**：checker 在 0902（226 eps）和 0826（181 eps）通过；0818 因 BE WTR 0
失败（符合预期）。

**决定**：协议 ready；执行需要单独的 per-session operator authorization。

**证据**：`HXE-E06-20261203/`，commit `060ed10`。

---

### E07 — 任务专用 3 类 detector

**问题**：能不能用伪标签训练一个 3 类 SKU detector 替代 centre50？

**做法**：

- YOLOv8n，3 类，224×224，40 epochs。
- 伪标签：Sprite/Coke 颜色 mask 框；BE WTR 中心 50% 框；fallback 中心框。
- forward 0826 train/val → 0902 test；reverse 0902 → 0826 test。

**结果**：

- 伪标签验证 mAP50：forward 0.985，reverse 0.984（对伪标签，不是人工框）。
- forward identity：episode macro-F1 0.522；BE WTR **0.00**、Coke 0.95、Sprite 1.00。
- reverse identity：0.653；BE WTR **0.16**、Coke 1.00、Sprite 1.00。
- centre50 参考：0.890 / 0.984。

**决定**：拒绝伪标签 detector 替代 centre50。detector 学到彩色瓶，学不到透明
水瓶；问题在标签/表示，不是模型容量。

**证据**：`HXE-E07-20261203/`，commit `05c4bc1`。

---

### E08 — Qwen + SAM3 顾问 probe

**问题**：工作区已有的 Orin SAM3 + Qwen3-VL-8B 顾问服务能不能帮忙？

**做法**：

- 确认 Orin 19.12 V；启动 Qwen3-VL-8B Q4_K_M + SAM3 3.0 1008px bf16。
- 用 0826/0902/0818 手腕帧，测试 prompts：`water bottle`、`clear plastic bottle`、
  `transparent glass bottle`、`bottle` 等。

**结果**：

- Coke/Sprite：SAM3 0.89–0.97，Qwen yes，框合理。
- BE WTR：`water bottle`/`clear plastic bottle` 大多 NO_MASK/SKIP/Qwen no；
  `transparent glass bottle` 只有 2/4 成功；`bottle` 会把旁边 Sprite 框进来，
  Qwen 仍判 yes（它只验证“是不是 bottle”，不验证 SKU）。
- 0818 ep2：Coca-Cola prompt 0.695 SKIP，目标 Coke 没找回。

**决定**：Qwen+SAM3 是 Coke/Sprite 的 mask 来源，但**不是可靠的 BE WTR 标注器**；
需要分离 sam_prompt 和 judge_query、SKU 级判断。

**证据**：`HXE-E08-20261203/`，commit `fc5e7a2`。

---

### E09 — target-aware BE WTR batch

**问题**：分离 SAM prompt 和 Qwen judge 后，能不能给 BE WTR 打标签？

**做法**：

- 修改 advisor：`sam_prompt=transparent glass bottle`，`judge_query` 用 SKU 级
  问题；返回 mask 内 green/red 比例。
- 40 帧（0826/0902 各 20 eps，最后一帧）；accept = JUDGE + yes + p_yes≥0.8 +
  green/red≤0.05。

**结果**：25/40 accepted（62.5%）；0826 10/20（50%），0902 15/20（75%）；
29 JUDGE（26 yes/3 no），11 SKIP，0 NO_MASK，0 colour rejects。抽查 accepted
样本都是透明 BE WTR。

**决定**：promising，但精度未测；下一步 gate 0.7 + clear-glass fallback。

**证据**：`HXE-E09-20261203/`，commit `ae8b808`。

---

### E10 — gate 0.7 + fallback + 首次重训

**做法**：

- gate 0.7；每帧先 `transparent glass bottle`，失败再 `clear glass bottle`。
- 30 eps/类/session，最后一帧，60 帧。
- 25 个 accepted 0826 帧的中心框替换为 SAM3 bbox，重训 forward detector。

**结果**：

- 51/60 accepted（85%）；0826 25/30（83%），0902 26/30（87%）；fallback 3 次全接受。
- 人工抽查 20/20 accepted 是透明 BE WTR；rejected 多数是正确目标被保守拒。
- 25 框重训：forward episode **0.671**，BE WTR **0.190**，Coke 1.0、Sprite 1.0
  （中心框 baseline 0.522 / 0.0 / 0.952 / 1.0）。

**决定**：SAM3 BE WTR 框方向正确，但 25 帧不够；扩到 8 帧/集。

**证据**：`HXE-E10-20261203/`，commit `6669e29`。

---

### E11 — 8 帧扩展与负结果

**做法**：

- 25 accepted 0826 eps × 8 帧 = 200 帧；同一 target-aware advisor。
- 逐帧 JSONL checkpoint（第一次失败后加）。

**结果**：

- 140/200 accepted（70%）；25/25 集有 2–8 帧；132 transparent + 8 clear。
- 140 框重训：forward episode **0.611**，BE WTR **0.214**，Coke **0.762**，
  Sprite 1.0。
- 对比：25 框 0.671/0.190；中心框 0.522/0.0。

**决定**：拒绝继续伪标签 detector 扩展。更多 SAM3 框只把 BE WTR 从 0.19 推到
0.21，却把 Coke 从 1.0 拉到 0.76；透明瓶框把背景 Coke/Sprite 包进来，标签噪声
是根因。

**过程事故**：

- 第一次 E11 到 100/200 时 SSH tunnel 断，误判为 Orin 宕机；实际是笔记本双
  192.168.5.0/24 网卡路由/tunnel 问题。Orin 一直 up。
- 改为 advisor bind 0.0.0.0、直接 LAN、逐帧 checkpoint 后完成。

**证据**：`HXE-E11-20261203/`，commits `c1f71c2` / `8120e96`。

---

### E12 — 导出人工可修正的 BE WTR 框集

**做法**：

- 把 E11 的 140 个 accepted 框导出为 YOLO + COCO + manifest + boxes.csv。
- 图片/标签/COCO 放仓库外；仓库只提交 exporter、manifest、summary 和说明。

**结果**：

- 140 图 / 140 框 / 25 eps / 0 skipped；bbox 面积 0.077–0.478。
- 17 个 label-like（<15%）、22 个 medium、101 个 whole-bottle。
- contact sheet 显示确实混有“只框 BE WTR 文字”和“整瓶”两类；必须人工修正。

**决定**：人工/半自动修正 140 框；未修正前不能当 detector 标签训练。

**证据**：`HXE-E12-20261203/`，commit `4108477`。

---

### E13 — DINO 参考图匹配 + backbone 对比

**问题**：不训练 3 类 detector，改用参考图 + DINO 匹配是否可行？

**做法**：

- 先用 JCR-MMR-002 mock gallery：5 张 centre50 参考图/类，跨会话测试。
- 再用操作员的 6 张真实商品图（2 张/类，front+back），centre-80% crop。
- DINOv2 ViT-S/14、ViT-B/14；SigLIP 2 base 对照；DINOv3 尝试。

**结果**：

- mock：0826→0902 max 0.834 / prototype 0.849；reverse 0.978。
- operator gallery：
  - **DINOv2 ViT-S：0.875 / 0.952（最好）**
  - DINOv2 ViT-B：0.830 / 0.915
  - SigLIP 2 base：0.778 / 0.869（Coke 1.0，但 BE WTR 0.50–0.74）
  - DINOv3：HF 401，`awaiting a review from the repo authors`，未测。
- 参考图是 5712×4284，直接 PNG base64 超过 advisor 12 MB 上限 → 缩到最长边 1280。

**决定**：DINOv2 ViT-S 是当前实测最优；最新/最大不等于最好（SigLIP2/ViT-B 都更差）。
DINOv3 是唯一未测的“最新”候选，等审批。

**证据**：`HXE-E13-20261203/`，commits `fe4acac` / `734e599` / `3009e94`。

---

### E14 — 先识别瓶子：SAM3 `bottle` top-1

**问题**：先检测瓶子，再裁图给 DINO 匹配，是否比 centre50 更好？

**做法**：SAM3 `bottle` top-1；6 张参考图用 SAM3 crop；DINOv2 ViT-S；
20 eps/类/session，最后一帧。

**结果**：

| session | SAM3 bottle crop | centre50 |
|---|---:|---:|
| 0826 | 0.770 | **0.884** |
| 0902 | 0.435 | **0.824** |

参考图侧 SAM3 crop 都很好（0.97–0.98）；失败在场景目标选择：`bottle` top-1
会挑最显著的瓶子，不是夹爪对准的目标；0902 BE WTR recall 只有 0.05。

**决定**：拒绝 generic bottle top-1；centre50 是更强的目标先验。

**证据**：`HXE-E14-20261203/`，commit `fd9102a`。

---

### E15 — top-K + 目标选择

**做法**：SAM3 `bottle` 返回 top-5；DINO 对每个候选打分；比较：
top1、centre-IoU、DINO-only、dino+centre、dino-gated。

**结果**：

| session | top1 | centre-IoU | DINO-only | dino+centre | E14 centre50 |
|---|---:|---:|---:|---:|---:|
| 0826 | 0.801 | **0.915** | 0.915 | 0.915 | 0.884 |
| 0902 | 0.435 | **0.837** | 0.670 | 0.837 | 0.824 |

**决定**：采纳 top-5 + **centre-IoU** 目标选择。top-1 不安全；DINO-only 会选
“匹配最自信的错瓶子”；centre 先验才是目标选择的关键。BE WTR 仍弱（0.80/0.55）。

**证据**：`HXE-E15-20261203/`，commit `4e96ad0`。

---

### E16 — Qwen 验证

**做法**：对 E15 centre-IoU 选中的 crop，先问 Qwen“是不是 DINO top-1”，否则问
top-2；p_yes≥0.8；否则 unknown。

**结果**：

| session | baseline | +Qwen top2 | coverage | accepted accuracy |
|---|---:|---:|---:|---:|
| 0826 | 0.915 | **0.931** | 83.3% | 94.0% |
| 0902 | 0.837 | 0.836 | 80.0% | 83.3% |

Qwen 只各纠正 1–2 个 top1 错误，多数是拒答（unknown 10–12 帧）；BE WTR 不变。

**决定**：Qwen 是 **abstention/quality gate**，不是 accuracy booster。用它标
unknown 给操作员复核，不要宣称提升准确率。

**证据**：`HXE-E16-20261203/`，commit `487ee6f`。

---

### E17 — BE WTR fallback

**做法**：只对 E16 的 unknown 帧，用 `transparent glass bottle` + SKU Qwen 重判；
接受则 BE WTR，否则保持 unknown/top1。

**结果**：

| session | unknown | accepted | baseline F1 | fallback F1 | BE WTR recall |
|---|---:|---:|---:|---:|---:|
| 0826 | 10 | 2（都对） | 0.9312 | 0.9312 | 0.80 → 0.80 |
| 0902 | 12 | 3（2 对 + 1 Sprite 误收） | 0.8359 | 0.8400 | 0.55 → 0.60 |

**决定**：收益很小，停止 prompt/threshold 调参。BE WTR 的瓶颈是透明瓶
检测/表示，不是措辞。

**证据**：`HXE-E17-20261203/`，commit `6af2b09`。

---

## 4. 关键转折点

1. **E02：视图比模型重要。** 前视 0.167 → 右手腕 0.847。E01 的负结论主要是
   协议缺陷。
2. **E03：identity 是方向性的。** 0826→0902 0.852，反向 0.617；不能把单向结果
   当成通用跨会话结论。
3. **E04：反向失败不是遮挡。** 0826 Sprite 40/40 clean；1–5 shot 校准能补。
4. **E05：centre50 是最佳 label-free crop。** gripper-centred bottom crop 更差。
5. **E07/E11：detector 路线失败。** 伪标签学不到透明瓶；更多伪标签反而伤 Coke。
6. **E13：参考图 + DINO 可行，但“最新”不等于最好。** ViT-S > ViT-B > SigLIP2；
   DINOv3 gated。
7. **E14/E15：目标选择是关键。** generic bottle top-1 选错瓶子；top-5 +
   centre-IoU 才把 0.435 拉到 0.837。
8. **E16/E17：Qwen 是门，不是分类器。** 高 accepted accuracy，但 BE WTR 不变。

---

## 5. 工程/流程问题记录

- **cache symlink 覆盖**：E03 action cache 通过 symlink 覆盖 E02 identity cache；
  首轮 LOSO 无效。之后 identity/action cache 分开目录，显式路径。
- **Orin tunnel/route**：笔记本同时有 `switch-lan` 和 `ums-robot` 两个
  192.168.5.0/24 接口，路由可能走错；E11 第一次 100/200 断线被误判为 Orin
  宕机，实际 Orin 一直 up。改用 advisor bind `0.0.0.0` + 直接 LAN + 逐帧
  checkpoint。
- **DINOv3 gated**：HF 登录成功（`JerichoCheng`），但所有 DINOv3 repo 返回 403
  `awaiting a review from the repo authors`；审批是阻塞，不是 token。
- **参考图 12 MB 上限**：5712×4284 商品图转 PNG base64 超过 advisor 限制；
  缩到最长边 1280 后再送。
- **SigLIP2 Xet 下载卡住**：`snapshot_download` 停在 3/6 文件；改用
  `curl -L -C -` 直接下载 1.5 GB `model.safetensors`。
- **prompt 调参递减收益**：E17 只 +0.004，且引入一个 Sprite→BE WTR 误收；
  停止继续加 prompt。

---

## 6. 最终结论与最佳链路

### 最佳 identity 链路（离线）

1. 主动右手腕近抓取视图；
2. centre50（或 SAM3 top-5 + centre-IoU 选目标）；
3. DINOv2 ViT-S/14 参考图匹配（2 refs/类即可）；
4. Qwen 作为 `unknown` gate；
5. BE WTR 低置信度回退 `transparent glass bottle`（收益有限）。

### 数字

- centre50 + 1–5 shot：forward **0.890** / reverse **0.984** /
  1-shot **0.997** / 5-shot **1.000**。
- DINOv2 ViT-S operator gallery：**0.875 / 0.952**。
- SAM3 top-5 + centre-IoU：**0.915 / 0.837**。
- Qwen gate：accepted accuracy **94% / 83%**，coverage **83% / 80%**。
- BE WTR：**0.80 / 0.55**，仍是弱类。

### 动作

- 无视觉增益；history Ridge 0.033 vs wrist+state 0.119。
- 不要 scale ACT；下一步是闭环任务成功或设计 state-counterfactual 数据集。

---

## 7. 采纳 / 拒绝 / 待办

**ADOPT**

- active right-wrist near-grasp；
- centre50；
- target-visibility gate；
- 1–5 shot calibration；
- SAM3 top-5 + centre-IoU；
- DINOv2 ViT-S 参考 gallery；
- Qwen `unknown` gate。

**REJECT**

- full front frame identity；
- generic `bottle` top-1；
- DINO-only candidate selection；
- 伪标签 detector 扩展；
- SigLIP 2 用于 BE WTR；
- 继续 BE WTR prompt 调参。

**INCUBATE / DEFER**

- E12 的 140 个人工可修正 BE WTR 框；
- DINOv3（HF 审批后）；
- 第三个 3 类 session（E06 协议 ready）。

**BLOCKED**

- 第三个 3 类 session 采集：需要 per-session operator authorization；
- 闭环动作：需要实机授权；
- DINOv3：`awaiting review`。

---

## 8. 分支与证据索引

| run | branch | head |
|---|---|---|
| E02 | `research/hxe-e02-20261203` | `ebdc93f` |
| E03 | `research/hxe-e03-20261203` | `6ee01fd` |
| E04 | `research/hxe-e04-20261203` | `3580e07` |
| E05 | `research/hxe-e05-20261203` | `2c15cfc` |
| E06 | `research/hxe-e06-20261203` | `060ed10` |
| E07 | `research/hxe-e07-20261203` | `05c4bc1` |
| E08 | `research/hxe-e08-20261203` | `fc5e7a2` |
| E09 | `research/hxe-e09-20261203` | `ae8b808` |
| E10 | `research/hxe-e10-20261203` | `6669e29` |
| E11 | `research/hxe-e11-20261203` | `8120e96` |
| E12 | `research/hxe-e12-20261203` | `4108477` |
| E13 | `research/hxe-e13-20261203` | `3009e94` |
| E14 | `research/hxe-e14-20261203` | `fd9102a` |
| E15 | `research/hxe-e15-20261203` | `4e96ad0` |
| E16 | `research/hxe-e16-20261203` | `487ee6f` |
| E17 | `research/hxe-e17-20261203` | `6af2b09`（run head；汇总 `24a8bc4`） |

每个 `HXE-Exx-20261203/` 目录包含：

```
README.md / HXE_Exx_REPORT.md / NEXT_ACTIONS.md / EXPERIMENT_REGISTRY.json
data/*.json
scripts/*.py
figures/*.png（部分 run）
```

总览：`runs/historical-experience-utilization/PROGRAM_SUMMARY-20261203.md`。

---

## 9. 复现入口

```bash
# identity cache（隔离目录，不要 symlink 到 action cache）
python runs/historical-experience-utilization/HXE-E02-20261203/scripts/hxe_e02_cache.py \
  --raw "<data-root>" --name 0826 --out "<identity-cache>"
python runs/historical-experience-utilization/HXE-E02-20261203/scripts/hxe_e02_cache.py \
  --raw "<data-root>" --name 0902 --out "<identity-cache>"

# E13 DINO operator gallery
python runs/historical-experience-utilization/HXE-E13-20261203/scripts/hxe_e13_dino_gallery.py \
  --cache-0826 "<0826.npz>" --cache-0902 "<0902.npz>" \
  --ref-dir "<references>" --ref-crop 0.8 --model dinov2_vits14 \
  --out "<results>/dino_gallery_operator.json"

# E15 top-K + centre-IoU
python runs/historical-experience-utilization/HXE-E15-20261203/scripts/sam3_topk_server.py \
  --ckpt "<sam3.pt>" --host 0.0.0.0 --port 8092
python runs/historical-experience-utilization/HXE-E15-20261203/scripts/hxe_e15_topk_select.py \
  --cache-0826 "<0826.npz>" --cache-0902 "<0902.npz>" \
  --ref-dir "<references>" --url "http://<orin>:8092/infer" \
  --per-class 20 --top-k 5 --out "<results>/topk_select.json"

# E16 Qwen verification
python runs/historical-experience-utilization/HXE-E16-20261203/scripts/qwen_judge_server.py \
  --qwen-url "http://127.0.0.1:8080/v1/chat/completions" --host 0.0.0.0 --port 8093
python runs/historical-experience-utilization/HXE-E16-20261203/scripts/hxe_e16_qwen_verify.py \
  --cache-0826 "<0826.npz>" --cache-0902 "<0902.npz>" \
  --e15 "<results>/topk_select.json" --url "http://<orin>:8093/judge" \
  --out "<results>/qwen_verify.json"
```

---

## 10. 边界

- 没有机器人运动、DDS 硬件链路或外部上传。
- JCR-MMR-002 `state` 是命令缓存；没有 measured task success。
- 原始数据、图像、crop、mask、模型权重和 cache 都在仓库外。
- DINOv2/SigLIP2 权重在本地 cache，不在仓库。
- 任何实机采集/动作都需要单独的 per-session operator authorization。
