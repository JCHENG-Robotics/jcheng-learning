# HXE-E11 — BE WTR expansion (blocked)

> Status: **blocked**. The 8-frame expansion started, reached 100/200 frames,
> then the Orin advisor connection dropped and the Orin became unreachable. No
> expansion results were saved and no retrain was run.

## What was attempted

- Expand the 25 accepted 0826 BE WTR episodes from E10 to all 8 frames (200
  frames).
- Use the target-aware advisor (gate 0.7, `transparent glass bottle` then
  `clear glass bottle` fallback, SKU-specific Qwen judge, green/red <=0.05).
- Replace the E07 central BE WTR boxes with the accepted SAM3 boxes and retrain
  the forward detector; target BE WTR recall >=0.5.

## What happened

- The batch client printed `0826 100 200` and then raised
  `http.client.RemoteDisconnected: Remote end closed connection without response`.
- The Orin did not answer SSH or ping afterwards. The laptop Wi-Fi gateway was
  reachable again after reconnecting `ums-robot`, so this was not a laptop route
  problem: the Orin itself went down (power/OS/service crash) during the GPU
  workload.
- The expansion client writes its JSON only at the end, so the 100-frame partial
  progress was lost. No labels were written; no retrain was run.
- The laptop `switch-lan` and `ums-robot` interfaces were restored to connected.

## Why this matters

The 2026-11-26 research report warned that 12 V adapters caused hard reboots
when loading Qwen/SAM3; 19.12 V was measured at the start of this run. The crash
under sustained SAM3+Qwen load suggests the supply may still sag or the Orin
thermally/OS resets under this workload. This is a local hardware check, not a
model result.

## Next

1. Local power cycle / serial-console check; inspect `journalctl`, thermal and
   the 19 V supply under load.
2. Rerun the expansion with **per-frame checkpointing** (write each result as it
   arrives) so a disconnect does not lose the batch.
3. Keep the request rate conservative and monitor the Orin temperature/power
   during the batch.
4. Only after the 8-frame expansion completes, retrain and test BE WTR recall
   >=0.5.
