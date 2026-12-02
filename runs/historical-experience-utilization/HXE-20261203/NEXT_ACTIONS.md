# Next actions — HXE-20261203

## P0
1. Review/merge system #140 (regression harness) and #141 (PiPER offset/status).
2. Keep the vision protocol frozen; do not scale ACT without a closed-loop
   task-success protocol.

## P1
1. Add a lift-slip check and a post-place visual check for the PiPER cell.
2. Turn the two-view disagreement into a runtime admission gate after a measured
   residual bound.
3. Run the vision protocol with a larger episode holdout if a task-success
   signal becomes available.

## P2
1. Promote the regression harness to a required gate only after a Board decision
   and a stable corpus hash.
2. Measure AR5 signs/zeros and the cell/tool frame before retargeting claims.
