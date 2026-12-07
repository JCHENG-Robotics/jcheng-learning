# Next actions — HXE-E02-20261203

## P0

1. **Re-run the action-contribution question with the active wrist.** E01's
   action comparison used wrist_left and a command-cache state. Use wrist_right
   and a state-ambiguous subset (same state, different correct action by object
   position/identity) or a closed-loop task-success signal. Do not scale ACT on
   the full-frame JCR-MMR-002 protocol.
2. **Keep the 5-shot calibration recipe as the deployment candidate.** Five
   episodes per class on a new session reached 0.965 macro-F1 with frozen
   features. No runtime integration until a perception/identity surface is
   agreed.

## P1

1. **Leave-one-session-out robustness.** Repeat 0826 -> 0902 with 0814/0817/0818
   as additional train or test sessions; report whether the 0.85-0.89 range
   holds.
2. **Replace the fixed 50-90% window with a detected grasp/crop.** The window is
   a heuristic; measure sensitivity to 40-80%, 60-95% and a gripper-close event.
3. **Add an instance-held-out split.** The current test shares SKU appearance
   and printed labels. A new physical instance of the same SKU (or a relabelled
   bottle) would separate appearance-based identity from label reading.

## P2

1. **Latency and memory.** Measure the frozen ResNet18 probe and the 5-shot
   calibration on the Orin/Pi target; the classification head is small, but the
   backbone cost must be measured before any runtime proposal.
2. **Ownership.** Decide whether the identity head belongs in
   `jcheng-perception` (advisory target metadata) or stays an offline
   `jcheng-learning` artifact. No cross-repo contract change without a
   `jcheng-interfaces` review.

## Do not

- Do not present E02 as an action-control result. It is an identity result.
- Do not report the E01 0.133 cross-session number as the visual limit; it is
  the full-frame/majority-baseline result.
- Do not commit the image cache or feature file to the repository.
