# π₀.₅ weights loader: the silent random vision tower

状态：代码已落库（`src/jcheng_learning/inference/pi05_weights.py` +
`src/jcheng_learning/policies/pi05.py`），回归用例
`tests/test_pi05_weights.py` 全绿；**未**用真实权重在本机跑过（本机无 π₀.₅
checkpoint）。

来源：5090 工作树 `ums-5090:~/rjx/rlt_piper_x`（无 git 历史），吸收台账
`3P1_renew/phase1-piperx-absorb/LEDGER.md` A1/A2。

## 1. 现象

某些 π₀.₅ checkpoint（`ema_final` 导出及其派生）的视觉塔键名是

```
...paligemma.model.vision_tower.embeddings.*
...paligemma.model.vision_tower.encoder.*
```

而 lerobot `PI05Policy` 期望

```
...paligemma.model.vision_tower.vision_model.embeddings.*
...paligemma.model.vision_tower.vision_model.encoder.*
```

两种加载路径都坏，且都不报错：

| 路径 | 行为 |
|---|---|
| `from_pretrained(strict=True)` | 整份 state_dict 抛异常；调用方若吞掉异常，模型**保持随机初始化** |
| `from_pretrained(strict=False)` | LLM 与 action expert 正确，**视觉塔随机** —— 策略等于"瞎的" |

动作误差这类数字看不出区别：策略仍会输出形状合法的 chunk。原作者的修复后与示范
相关系数 0.9987（同一批 3000 步 checkpoint），这是"修好了"的判据。

## 2. 吸收成的形状

| 原（5090） | 现在（jcheng-learning） | 说明 |
|---|---|---|
| `rlt/vla.py::remap_state_dict` | `inference/pi05_weights.py::remap_vision_tower_keys` | 纯函数，幂等，不 import torch |
| `rlt/vla.py::load_policy` | `policies/pi05.py::load_pi05_policy` | 先 `strict=False` 建结构，再 remap + `strict=True` 复载，**missing/unexpected 非零即抛** |
| `rlt/vla.py::PrefixExtractor` | `policies/pi05.py::Pi05PrefixExtractor` | 接口不变：`encode(raw) -> (prefix, pad)` |

### 2.1 为什么分两个包

`tests/test_m3_inference_core.py::test_inference_package_has_no_runtime_imports`
逐字扫描 `inference/*.py`，禁止出现 `import torch` / `import lerobot`。这条边界先
抓到过一次（初版把 loader 放在 `inference/` 直接失败），所以：

- `inference/pi05_weights.py` —— 纯键名运算与 `LoadReport`，任何环境可导入；
- `policies/` —— 唯一允许写 torch/lerobot 的地方，且仍为**函数内延迟导入**。

### 2.2 失败要可数，不要可吞

`LoadReport` 记录 `total / remapped / missing / unexpected`，`assert_clean()`
抛出的消息带稳定拒绝码 `ARTIFACT_MISMATCH`（与 `inference/models.py` 的其余码同
族），运行日志可直接回溯到推理契约。

## 3. 验证

```bash
python -m pytest tests/test_pi05_weights.py -q     # 6 项，无需 torch/权重
```

用例断言的是**键集合**而非数值：修复后的键集合与"模型键集合"相等、未修复的
checkpoint 会被判脏、remap 幂等、常量 `.vision_tower.` / `vision_model.` 若被
lerobot 改名会在这里先炸。

在有权重的环境里补一步（本机未做）：

```python
from jcheng_learning.policies.pi05 import load_pi05_policy
p = load_pi05_policy("<ckpt>", "cuda")     # 不抛 = 视觉塔已正确加载
```

## 4. 已知限制

1. **未用真实权重验证**。本机无 π₀.₅ checkpoint；只有键名层面的证明。
2. **lerobot 版本敏感**：`pi05.py` 用到 `_preprocess_images`、`embed_prefix`、
   `_prepare_attention_masks_4d`、`paligemma_with_expert.forward` 等 0.7.x 私有
   接口；本仓 `lerobot` extra 钉在 0.7.0，5090 侧是 0.7.1。升级 lerobot 时须重跑
   第 3 节的加载检查。
3. **prefix 的 padding 口径（来自 FlashRT/Thor 笔记，A 级）**：同一份 prefix 可能
   有两种合法解释 —— `state_prompt_mode="fixed"` 下 `last_prefix` 有 968 行但只有
   828 行有效（padding 在设备侧被 mask），预 tokenize 到 200 再 `set_prompt` 则
   968 行全被视为有效。**形状相等不构成证据**：下游（RL token 编码器）必须按训练
   时的 mask 口径对齐，否则 `z_rl` 直接失真。
4. **lerobot 会自己上 GPU**：实测（2026-12-03，5090）`PI05Policy.from_pretrained(...)`
   即使调用方传 `device="cpu"`，内部仍把模型搬到 cuda；两张卡被占满时直接 OOM。纯 CPU
   加载必须 `CUDA_VISIBLE_DEVICES=""`，否则 `device` 参数不生效。
5. 本次**没有**吸收 RLT 训练侧（`rlt/model.py`、`train.py`、`cache.py`、`probe.py`）。
   那是研究代码，归属见吸收台账 A2 与 `jcheng-research` 的 reference 记录。
