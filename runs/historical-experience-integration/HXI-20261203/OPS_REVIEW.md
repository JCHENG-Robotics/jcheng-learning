# Ops review — HXM-20261202 runtime findings

> Independent triage of F5-01…F5-05 from the historical-motion stress run.
> No safety threshold is relaxed. Only F5-05 is a confirmed software defect and
> has a fix PR; the rest are interface/data-protocol items.

## Classification

| finding | class | confirmed defect? | disposition |
|---|---|---|---|
| F5-05 rate-limited frame is soft; `finish()` can report COMPLETED | **software defect** | yes | fixed in `jcheng-system` PR #139; regression test `tests/test_stream_rate_limit_terminal.py`; status **Verification** |
| F5-04 default 20 commands/s cap vs 25 Hz teleop | **interface semantics / documentation** | no | debt candidate: document the cap and pacing in the streaming contract; owner System + Interfaces |
| F5-02 `stream()` has no frame-level idempotency | **interface semantics unclear** | no | contract-review item: decide whether frames carry idempotency or sequence identity |
| F5-03 `stream()` does not enforce frame order | **interface semantics unclear** | no | contract-review item: the producer/executor must own sequence identity |
| F5-01 raw 25 Hz steps exceed the 0.08 rad start-distance rule | **data/execution protocol incompatibility** | no | not a defect; `jcheng_learning.experience.resample_for_stream` provides constraint-aware resampling/time-scaling |
| F5-06 committed manifest referenced missing action-model figures | **evidence packaging defect** | yes | fixed in `jcheng-learning` commit `6d8551a`; manifest hash check passes |

## Why F5-05 is a defect

The arbiter's contract says a rejected stream frame aborts the stream. The rate
limit was the one rejection path that returned `REJECTED` without completing or
clearing the active motion. The active stream could resume after the window, and
`finish()` returned `COMPLETED` even though a frame had been dropped. A producer
cannot distinguish this from a clean motion. The fix makes the frame terminal
(`ABORTED/RATE_LIMITED`) and does not change any threshold, lease or safety rule.

## Why the others are not defects

- **F5-04** is a real throughput limit (20 commands/s), but it is a constructor
  default, not a hidden validation failure. The correct action is to publish the
  pacing contract and decide whether the cap is a profile setting.
- **F5-02/F5-03** depend on a contract that has not defined frame identity or
  ordering. Changing them unilaterally would invent semantics.
- **F5-01** is a producer obligation: 25 Hz teleop carries steps above 0.08 rad.
  The safety rule is correct; the producer must interpolate or time-scale.
- **F5-06** was a repository `.gitignore` interaction, not a runtime defect.

## Debt candidates (not silently registered)

| proposed id | title | owner | prerequisite |
|---|---|---|---|
| TD-HXM-01 | stream frame idempotency semantics | Interfaces + System | contract review |
| TD-HXM-02 | stream frame ordering and sequence identity | Interfaces + System | contract review |
| TD-HXM-03 | document and profile the 20 commands/s pacing cap | System | profile decision |
| TD-HXM-04 | historical-motion resampling contract for producers | Learning + System | none; utility exists |

Formal registration is left to the Ops owner; this document is the review input,
not an automatic registry write.

## Verification evidence

- Red test on `origin/main`: `REJECTED` vs expected `ABORTED`.
- Green test with the fix; streaming regression suite passes.
- Full ROS-free `jcheng-system` suite passes locally.
- PR: https://github.com/JCHENG-Robotics/jcheng-system/pull/139
