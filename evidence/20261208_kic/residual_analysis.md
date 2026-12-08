# KIC G1.1 — residual analysis of the 94 states

- Raw frames: **26127**; native frames: **25541**; episodes: **51**.
- Native states matched in order: **25541**; unmatched: **0**.
- Skipped raw frames: **586** (documented dedup: 586).
- Skipped with a duplicated state elsewhere: **492**.
- Skipped with a unique state: **94**.
- Maximum matched absolute residual: **0.000e+00**.

## Per-joint matched residual

| Joint | Max | Median | RMSE | P95 | P99 |
|---|---:|---:|---:|---:|---:|
| joint1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| joint2 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| joint3 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| joint4 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| joint5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| joint6 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| gripper | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |

## Unique skipped states

| Joint | Signed mean | Signed median | Abs max | Abs P95 |
|---|---:|---:|---:|---:|
| joint1 | -0.000062 | 0.000000 | 0.005323 | 0.000012 |
| joint2 | -0.000038 | 0.000000 | 0.003927 | 0.000024 |
| joint3 | -0.000099 | 0.000000 | 0.006370 | 0.000018 |
| joint4 | 0.000092 | 0.000000 | 0.007505 | 0.003588 |
| joint5 | -0.000303 | 0.000000 | 0.014853 | 0.004874 |
| joint6 | 0.000101 | 0.000000 | 0.010018 | 0.005050 |
| gripper | 0.000160 | 0.000000 | 0.003000 | 0.001900 |

## Attribution

The native states are an exact ordered subsequence of the mapped raw states.
The 586 skipped raw frames equal the documented duplicate-image import drop.
The 94 'residual' states are dropped frames whose state is not repeated elsewhere,
not a conversion or mapping error. No native state is unmatched.

This is a data-lineage result, not a physical validation. The image hashes were
not re-read here; a future image-level check can name the duplicate pair.
