# Next actions — HXE-E11-20261203

## P0

1. **Recover the Orin locally.** Power cycle / serial console; inspect
   `journalctl` around the drop, thermals and the 19 V supply under load. Do not
   retry the GPU batch remotely until the Orin is back and stable.
2. **Add per-frame checkpointing** to `hxe_e11_expand.py` before the rerun. The
   current client writes JSON only at the end, so the 100-frame partial run was
   lost.

## P1

1. **Rerun the 8-frame expansion** for the 25 accepted 0826 episodes (200
   frames) with a conservative request rate and thermal/power monitoring.
2. **Replace the E07 BE WTR central labels** with the accepted SAM3 boxes and
   retrain forward; target BE WTR recall >=0.5 and overall near centre50 0.890.
3. **Repeat for 0902/reverse** if forward improves.

## P2

1. **Hybrid fallback** if BE WTR still lags: detector for Coca-Cola/Sprite,
   centre50 for BE WTR.
2. **Third session** and **closed-loop action** remain as before.

## Do not

- Do not claim E11 results; the run did not save data or retrain.
- Do not retry the Orin GPU workload until power/thermal/OS is checked.
- Do not commit raw frames, overlays, masks, datasets or weights.
