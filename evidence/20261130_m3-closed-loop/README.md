# M3 mock closed loop — intent → system intake (2026-11-30)

Status: **L2 mock integration, 2026-11-30.** Local Jazzy host, simulated plant,
real formal checkpoint. No robot, no device, no vendor stack and no hardware
claim. This is an integration record, not a policy-quality, closed-loop-control
or acceptance result. It covers the post-fix run and includes the pre-fix log
that exposed the executor defect.

## 1. What ran

One host, five processes; domains 43 (simulation) and 42 (capability):

| Process | Role | Domain | Source |
|---|---|---|---|
| `jcheng_simulation_robots` mock plant | `piper_x`, 6 joints + gripper, 50 Hz, initial pose = `ep_0050` validation frame 0 | 43 | `~/.cache/jcheng-build/skill-loop/sim` |
| `jcheng_runtime` | mock system stack, safety/lease/arbiter, sim bridge | 42 + 43 | `jcheng-system` worktree `feat/state-relay-20261130`, interfaces v0.5.0 |
| `arm_lease.py` | reset safety, arm, take the `arm` lease (holder `m3-e2e`, exclusive, 300 s, `deadman_required=false`) | 42 | `harness/arm_lease.py` |
| `frame_feeder.py` | 240 of 388 held-out `ep_0050` frames as JPEG `CompressedImage` on both camera topics, 20 Hz | 42 | `harness/frame_feeder.py` |
| learning inference node | this repository; formal checkpoint `008000`, CUDA, task `商品整理` | 42 | this branch |

The node publishes `/jcheng/intent/skill` (best effort, depth 1). The system
`SkillIntake` validates it, samples the 50-step chunk at 10 Hz and sends bounded
`JOINT_STEP` commands through the arbiter and the simulated hardware bridge to
the mock plant.

Parameters in this run (a test override, not the deployment defaults):
`max_rate_hz=5.0`, `observation_age_max_ms=500` (the system intake's upper
bound), `max_step_rad=0.3`, `max_gripper_step_m=0.1`.

## 2. Pre-fix observation (same topology, 19:30 local)

`before/learning.log` is the run with `rclpy.spin` (single-threaded executor)
on `origin/main`'s node. The 0.3–0.8 s policy call occupied the only executor
thread, so the observation callbacks were not serviced while it ran:

- `intent refused: stale_observation: age 850221759 ns > 500000000 ns` and a
  second one at 563828132 ns (warnings are throttled to 2 s, so this is a lower
  bound on occurrences);
- SIGINT arrived during a publish: the node died with
  `RCLError: Failed to publish: publisher's context is invalid` and a traceback;
- 78 intents (`seq=0`…`77`) produced 235 `COMPLETED` `JOINT_STEP` records over
  28 s.

That run is not a throughput baseline: it kept the executor busy by not
servicing observations, and it exited through the crash. It is the failure mode
the fix addresses.

## 3. Fix under test

- `MultiThreadedExecutor(num_threads=2)`; subscriptions in a
  `MutuallyExclusiveCallbackGroup`, the inference timer in a
  `ReentrantCallbackGroup`.
- A non-blocking `_tick_lock` is the serialization point: a timer event during
  an inference returns immediately instead of running a second policy. The
  timer group **must** be reentrant — a mutually exclusive timer stays "ready"
  while its group is busy, so the other executor thread spins on the wait set
  and starves the inference thread (an intermediate build measured ~10 s per
  tick this way).
- The three cached messages are read under one lock as a consistent snapshot.
- Shutdown: `rclpy.ok(context)` checks before/after the inference, `RCLError`
  around the publish, `ExternalShutdownException`/`KeyboardInterrupt` handling
  in `main`, and `executor.shutdown()` before destroying the node.
- Three node tests cover the behavior: subscriptions progress while the policy
  blocks, ticks never overlap, and a shutdown during inference drops the intent
  without publishing.

## 4. Result (after)

| quantity | value |
|---|---:|
| intents published | 16 (`seq=0`…`15`) |
| `JOINT_STEP` evidence records | 85 |
| outcomes | 85 × `COMPLETED`, `bus_verified=true` |
| window | 2026-11-30T11:52:16.19Z → 11:53:15.64Z (60 s) |
| `stale_observation` refusals | 0 |
| `step_too_large` refusals (policy, logged) | 3 (deltas 0.303–0.359 rad > 0.3; warnings are throttled to 2 s) |
| node shutdown | exit 0, no traceback |

The simulated arm moved from the validation frame-0 pose to a new pose, e.g.
`joint2` 0.155 → 1.059 rad, `joint3` 0.0 → −0.646 rad, `joint4` 0.302 →
0.868 rad, `joint6` 0.270 → −0.110 rad. Every step was re-read through the
mock hardware port (`bus_verified=true`); the record is `runtime-evidence.jsonl`
(85 lines, `source=jcheng-learning`, profile
`sha256:65bc9254…d72090fc1e`).

At shutdown the node logged three rclpy `Destroyable` teardown notices; there
was no exception traceback and the process exited 0. The runtime's sim-bridge
thread prints a shutdown traceback in `runtime.log` (system-side, unrelated to
this node).

## 5. Limits

- The camera frames are an open-loop replay of `ep_0050`; they do not follow the
  simulated arm. This proves the intent → intake → bounded-step wiring, not
  closed-loop control or policy quality.
- Inference latency in this run was 4–7 s per chunk on a loaded host (the
  adapter alone measures 0.26–0.3 s). Since the system deadman is 0.5 s, each
  accepted intent contributes about 5 steps before the session aborts and the
  next intent restarts it. The loop rate is host-bound and is not a claim.
- The three `step_too_large` refusals are policy behavior: the core refuses the
  whole chunk when an adjacent step exceeds `max_step_rad`; the system never
  sees those chunks.
- No gripper execution: the intake validates gripper positions but does not
  execute them in this slice.
- The lease is an operator test helper with `deadman_required=false`; there is
  no heartbeat owner yet. No hardware is involved.
- `harness/` contains the scratch helpers copied from `~/.cache/jcheng-e2e/`;
  they are not product nodes and contain host-specific absolute paths.

## 6. Files

| File | Content |
|---|---|
| `learning.log` | post-fix node log (publishes, refusals, shutdown) |
| `runtime.log` | system runtime log |
| `runtime-evidence.jsonl` | 85 accepted `JOINT_STEP` records |
| `plant.log` | mock plant (including the idle-hold notices) |
| `feeder.log` | frame feeder; its SIGINT teardown prints a double-shutdown traceback (scratch script) |
| `lease.log` | reset / arm / lease result |
| `status.log`, `summary.txt` | run orchestration and counters |
| `before/learning.log` | pre-fix single-threaded run (defect evidence) |
| `harness/` | frame feeder, lease helper, node runner, orchestration script |

## 7. Reproduce

```bash
# prerequisites: Jazzy host, jcheng-interfaces v0.5.0 install, learning venv
# with the training extra, the formal checkpoint and the lerobot-val export.
RUN_SECONDS=60 bash harness/run_loop.sh /tmp/m3-closed-loop
```

The script starts the plant, waits for a fresh state on domain 42, resets/arms
and takes the lease, starts the feeder and the node, waits for the first intent,
runs for `RUN_SECONDS`, then stops the node first (exercising shutdown) and
collects the logs. The paths at the top of `harness/run_loop.sh` are this host's
checkouts; adjust them for another host. The committed copy resolves the helper
scripts from `harness/`; the original run used the same files from
`~/.cache/jcheng-e2e/`.
