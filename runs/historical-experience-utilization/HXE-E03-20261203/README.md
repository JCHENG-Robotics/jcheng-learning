# HXE-E03-20261203 — session-held-out identity and state-ambiguous action

Offline, local-only follow-up to HXE-E02. No real-robot motion, no DDS hardware
path, no external upload.

## Result in one line

**Identity:** 0826 -> 0902 reaches **0.852** macro-F1, but the reverse
0902 -> 0826 is **0.617** (Sprite recall 0.36-0.48); transfer is directional,
not symmetric.

**Action:** the active wrist gives **no action advantage**, even on the
high-state-error subset (state 0.110 vs wrist+state 0.238 MAE h8; action
history 0.033 in the Ridge control). The command cache dominates.

## Start here

- [HXE_E03_REPORT.md](HXE_E03_REPORT.md)
- [HXE_E03_PROTOCOL.json](HXE_E03_PROTOCOL.json)
- [NEXT_ACTIONS.md](NEXT_ACTIONS.md)
- [data/loso.json](data/loso.json)
- [data/action.json](data/action.json)
- [figures/e03_loso.png](figures/e03_loso.png)
- [figures/e03_loso_confusion.png](figures/e03_loso_confusion.png)
- [figures/e03_action_mlp.png](figures/e03_action_mlp.png)
- [figures/e03_action_linear.png](figures/e03_action_linear.png)

## Key tables

Identity (active wrist, frozen ResNet18 + linear):

| held-out test | train | macro-F1 |
|---|---|---:|
| 0826 all | 0902 all | 0.617 |
| 0826 all | 0902 balanced | 0.698 |
| 0826 E02 holdout | 0902 balanced | 0.734 |
| 0902 all (42/class) | 0826 all | **0.852** |
| 0818 2-class diagnostic | 0826+0902 | 0.882 (excluded from 3-class claim) |

Action (MAE h8, rad; lower is better):

| condition | full test | state-ambiguous subset |
|---|---:|---:|
| state | 0.074 | 0.110 |
| action history | 0.083 | 0.117 |
| wrist + state | 0.218 | 0.238 |
| wrist + state + history | 0.183 | 0.181 |
| shuffled wrist + state | 0.157 | 0.173 |
| history (Ridge) | **0.022** | **0.033** |
| wrist + state (Ridge) | 0.112 | 0.119 |

## Boundary

JCR-MMR-002 state is a command cache and task labels are episode-level strings, not
measured success. The action test is offline MAE, not closed-loop success. The
identity test is one pair of sessions, with 0818 excluded as a 2-class
diagnostic. No real robot, no DDS path, no production claim. Raw data, image
caches, features and checkpoints stay outside the repository.
