# Model card — best candidate



| field | value |
|---|---|
| name | tcn_residual (best learned by h8) |
| input | 10 × 16 teleop actions, normalised |
| output | 8 × 16 actions |
| parameters | 282112 |
| training | 12 epochs, AdamW, cosine schedule |
| test MAE h1 / h8 | 0.00347 / 0.02077 rad |
| status | **PROMISING as a baseline, REJECTED as a superiority claim** |
| not claimed | closed-loop policy, task success, physical joint accuracy |

Checkpoints: `$HXM_OPERATOR_ROOT/artifacts/phase3/checkpoints/`.
Configs: `$HXM_OPERATOR_ROOT/artifacts/phase3/training_configs/`.
