# Next actions

## P0 — protect the verified assets

1. **Register the corpus identity and the visual reality.** The 8 raw LeRobot
   exports are the visual dataset of record; the native store is the ROS-free
   action cache. Record `jcr-mmr-002`, the SHA manifest and the truth class.
2. **Do not publish raw data.** `license=owner-authorized`, `redistribution=none`,
   `consent=not-recorded`. Publish only this report and derived aggregates.
3. **Keep the runtime findings as regression cases.** Add a `RATE_LIMITED` frame
   test and a `raw 25 Hz step >0.08 rad` test to the system gate after a design
   decision, not silently.

## P1 — highest-value follow-ups

1. **Runtime contract decision.** Is a rejected stream frame terminal? If yes,
   change `MotionArbiter.stream()` and add red/green tests; if no, add a
   dropped-frame count to the terminal result and document <=19 Hz pacing.
2. **Primitive library v2.** Re-estimate per session cohort (early dual-arm vs
   late right-arm), add gripper event context, and validate the transition
   grammar on held-out sessions. Keep it candidate-only.
3. **Action model with a residual/persistence head.** The ridge one-step result
   says a model should predict a delta from the last action, not the absolute
   pose. Re-run TCN/GRU with a residual target and judge at horizon 8/rollout.
4. **ACT longer run.** 2500 steps on 34 episodes is a baseline, not a converged
   policy. Train on the full 200-episode session with a larger budget and an
   episode-held-out protocol; then test cross-session.

## P2 — research bets

1. **Calibrated JCR-MMR-002 -> PiPER retargeting.** Measure the AR5 signs/zeros and the
   cell frame, then replace the fitted 180-degree yaw with a measured transform.
   Orientation and the 7th joint remain open.
2. **Bimanual coordination model.** The L4-R4 coupling (r=0.61) and 45%
   both-moving frames suggest a shared transport controller; model it explicitly
   rather than as two independent arms.
3. **SmolVLA / larger visual policy.** Only after ACT is converged and the
   offline protocol is stable; 6 GB VRAM is tight and the corpus has no
   task-success labels.

## Blocked / do not start

- Any real-robot motion from this run. No per-session operator authorization was
  given and none is implied by the offline results.
- Absolute pose or metric TCP claims from the JCR-MMR-002 command cache.
- Registering any primitive as a production skill.
- Publishing data, checkpoints or the corpus to an external service.
