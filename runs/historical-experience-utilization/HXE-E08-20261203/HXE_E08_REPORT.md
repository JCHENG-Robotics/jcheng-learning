# HXE-E08 — Qwen + SAM3 advisory probe

> Offline probe only. No robot motion, no DDS, no device access. The Orin
> services were stopped after the probe.

## 1. Why

The E07 pseudo-label detector failed on the clear BE WTR bottle. The workspace
already has a tested **SAM3 + Qwen3-VL-8B advisory service** on the AGX Orin
(`jcheng-research` 2026-11-26 report). E08 asks whether that service can produce
usable BE WTR masks/boxes, and whether Qwen's judge is enough to select the
target product.

## 2. Setup

- Orin power confirmed at **19.12 V** (ina3221 in1/in2); 19 V is the known
  stable prerequisite (12 V caused hard reboots in the earlier report).
- Qwen3-VL-8B-Instruct Q4_K_M + Q8_0 mmproj (llama.cpp, `127.0.0.1:8080`);
  SAM3 3.0 at 1008 px, bf16 (`127.0.0.1:8090`, `/infer`).
- Health: `{"ok":true,"model":true,"qwen":true}`; SAM3 load ~17 s.
- Client: laptop SSH tunnel to the advisor; frames are JCR-MMR-002 identity-cache wrist
  images (224x224), base64 PNG.
- Probe size: 17 first-run requests + 21 BE WTR prompt-variant requests. No
  robot, no dataset materialization.

## 3. Results

### 3.1 Coca-Cola / Sprite

| session | frame | prompt | SAM3 score | Qwen | bbox |
|---|---|---|---:|---|---|
| 0826 | ep40 | Coca-Cola bottle | 0.891 | yes (1.00) | [43,35,223,174] |
| 0826 | ep41 | Coca-Cola bottle | 0.918 | yes (0.98) | [42,35,223,175] |
| 0826 | ep0 | Sprite bottle | 0.914 | yes (1.00) | [42,36,223,175] |
| 0826 | ep1 | Sprite bottle | 0.914 | yes (1.00) | [42,39,223,174] |
| 0902 | ep5 | Coca-Cola bottle | 0.902 | yes (0.71) | [83,0,158,223] |
| 0902 | ep6 | Coca-Cola bottle | 0.949 | yes (0.94) | [82,0,159,223] |
| 0902 | ep10 | Sprite bottle | 0.867 | yes (1.00) | [85,0,157,222] |
| 0902 | ep11 | Sprite bottle | 0.969 | yes (1.00) | [82,0,157,223] |

Coke/Sprite are clean: high SAM3 scores and Qwen yes. Visual overlays show the
expected bottle.

### 3.2 BE WTR (the hard class)

| session | frame | prompt | score | gate | Qwen | finding |
|---|---|---|---:|---|---|---|
| 0826 | ep81 | water bottle | 0 | NO_MASK | — | no mask |
| 0826 | ep81 | clear plastic bottle | 0.762 | SKIP | — | low score |
| 0826 | ep81 | transparent glass bottle | 0.77 | SKIP | — | low score |
| 0826 | ep81 | bottle | 0.926 | JUDGE | **no (0.41)** | mask is a Sprite at the top edge |
| 0826 | ep82 | transparent glass bottle | **0.809** | JUDGE | **yes (0.98)** | mask covers the clear BE WTR bottle |
| 0826 | ep82 | bottle | 0.961 | JUDGE | yes (0.80) | mask is a small top region, not the target |
| 0902 | ep0 | water bottle | 0.66 | SKIP | — | low score |
| 0902 | ep0 | clear plastic bottle | 0.816 | JUDGE | **no (0.14)** | mask not accepted |
| 0902 | ep0 | transparent glass bottle | 0.703 | SKIP | — | low score |
| 0902 | ep0 | bottle | 0.953 | JUDGE | **yes (0.95)** | **mask is the left Sprite, not BE WTR** |
| 0902 | ep1 | transparent glass bottle | **0.84** | JUDGE | **yes (0.94)** | tall clear bottle |
| 0902 | ep1 | bottle | 0.969 | JUDGE | yes (1.00) | narrow clear bottle |

`glass bottle`, `BE WTR bottle` and `empty bottle` produced **NO_MASK** on all
four BE WTR frames. `water bottle` / `clear plastic bottle` are mostly
NO_MASK/SKIP/Qwen-no. `transparent glass bottle` is the best prompt, but works
on only 2/4 probed frames. `bottle` is unsafe: it can mask a different bottle
and Qwen still says yes because the judge asks "is this a bottle?", not "is this
the BE WTR target?".

### 3.3 0818 ep2 (Coca-Cola label, foreground Sprite)

- Prompt `Coca-Cola bottle`: score 0.695, SKIP, bbox [70,49,105,66]; no Qwen
  judgment. The foreground Sprite is not accepted as Coca-Cola, which is
  correct, but the target Coke is not recovered either.

## 4. Verdict

**Qwen + SAM3 is useful for Coca-Cola/Sprite and not yet a reliable BE WTR
labeler.** The current advisor's Qwen judge is **category-level**, not
SKU-level: with prompt `bottle`, it accepts the wrong bottle. The SAM3 text
prompt is also highly sensitive (`glass bottle` → NO_MASK; `transparent glass
bottle` → sometimes the target).

To use it for E07 BE WTR labels, the advisor needs:

1. **Separate SAM prompt and judge query.** Keep `transparent glass bottle` for
   SAM3, but ask Qwen: "Is the highlighted region the BE WTR transparent glass
   bottle with a white label — not a Sprite or Coca-Cola bottle?".
2. **Multi-mask candidates.** SAM3 should return several masks/prompts; Qwen
   selects the target; reject masks dominated by green/red product pixels.
3. **Coverage/precision audit.** Run a BE WTR batch (e.g., 20 episodes/class),
   spot-check 20-30 masks; if precision ≥80%, use the accepted masks/boxes as
   BE WTR labels for E07 retraining.
4. Otherwise, fall back to manual/semi-manual BE WTR boxes.

The current probe is too small to estimate precision; it only establishes the
failure mode and the prompt sensitivity.

## 5. Limits

- 17 + 21 requests on a handful of frames; no ground-truth masks.
- Qwen `p_yes` is a category-level judge, not a SKU/target judge.
- The advisor was stopped after the probe; no persistent service.
- No robot, no DDS, no action; no production claim.

## 6. Reproduction

- Probe script: `scripts/hxe_e08_qwen_sam3_probe.py`.
- Data: `data/probe.json` (first run), `data/prompt_variants.json` (BE WTR prompt
  variants, manually transcribed).
- Service: the existing Orin SAM3+Qwen advisor (see the 2026-11-26
  `jcheng-research` report) started manually; client via SSH tunnel to
  `127.0.0.1:18090/infer`. The service was stopped after the probe.
