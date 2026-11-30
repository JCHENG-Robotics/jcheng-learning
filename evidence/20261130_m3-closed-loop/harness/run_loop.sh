#!/usr/bin/env bash
# Rerun the M3 mock closed loop with the executor fix.
#
# plant (domain 43) -> system runtime (domain 42, sim bridge)
#   -> learning inference node (real checkpoint, domain 42) + held-out frame feeder
#   -> SkillIntent -> system SkillIntake -> JOINT_STEP on the mock plant.
#
# Local mock only. No hardware, no lease heartbeat, no motion authority claim.
set -uo pipefail

WS=/home/jerichocheng/01_Projects/jcheng-robotics
W=$WS/.worktrees/state-relay-20261130
E2E=/home/jerichocheng/.cache/jcheng-e2e
SIM_WS=/home/jerichocheng/.cache/jcheng-build/skill-loop/sim
VENV=/home/jerichocheng/.cache/jcheng-learning/venv
INTERFACES=$WS/.ros-build/m3/install
MODEL_SHA=sha256:29de9ffe7a402e113b93d0ac3a0a1452f215b497c5c1067f4f9dfcf355b25ec4
OUT=${1:?output directory}
RUN_SECONDS=${RUN_SECONDS:-45}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$OUT"
STATUS="$OUT/status.log"
: >"$STATUS"
log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$STATUS"; }

set +u
source /opt/ros/jazzy/setup.bash
source "$INTERFACES/local_setup.bash"
set -u
RUNTIME_PYTHONPATH="$(find "$W/ros2_ws/src" -maxdepth 1 -mindepth 1 -type d -name 'jcheng_*' | paste -sd:)"
LEARN_PYTHONPATH="$WS/jcheng-learning/ros2_ws/src/jcheng_learning_inference:$WS/jcheng-learning/src"

wait_log() { # file pattern timeout_s
  local file=$1 pattern=$2 limit=${3:-30} i=0
  while (( i < limit )); do
    grep -q "$pattern" "$file" 2>/dev/null && return 0
    sleep 1
    i=$((i + 1))
  done
  return 1
}

stop() { # pid name
  local pid=$1 name=$2 i=0
  [[ -n "${pid:-}" ]] || return 0
  log "stop $name (pid=$pid)"
  kill -INT "$pid" 2>/dev/null
  while (( i < 40 )); do
    state=$(ps -o stat= -p "$pid" 2>/dev/null)
    [[ -z "$state" || "$state" == Z* ]] && break
    sleep 0.5
    i=$((i + 1))
  done
  if [[ -n "${state:-}" && "$state" != Z* ]]; then
    log "stop $name timeout; SIGTERM"
    kill -TERM "$pid" 2>/dev/null
    sleep 2
  fi
  kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  log "$name exit=$?"
}

wait_fresh_state() { # domain timeout_s
  local domain=$1 limit=${2:-40} i=0
  while (( i < limit )); do
    if ROS_DOMAIN_ID="$domain" timeout 5 ros2 topic echo --once \
        /jcheng/telemetry/state 2>/dev/null | grep -q 'fresh: true'; then
      return 0
    fi
    sleep 1
    i=$((i + 1))
  done
  return 1
}

PLANT_PID=""; RUNTIME_PID=""; FEEDER_PID=""; LEARNING_PID=""

# 1. mock plant on domain 43
(
  set +u
  source "$SIM_WS/install/local_setup.bash"
  set -u
  export ROS_DOMAIN_ID=43
  exec "$SIM_WS/install/jcheng_simulation_robots/lib/jcheng_simulation_robots/mock_plant" \
    --ros-args -p profile_file:="$E2E/robot/piper_x/robot.yaml"
) >"$OUT/plant.log" 2>&1 &
PLANT_PID=$!
log "plant started pid=$PLANT_PID"
if ! wait_log "$OUT/plant.log" "mock plant ready" 20; then
  log "FATAL plant did not start"; exit 1
fi

# 2. system runtime on domain 42 with the domain-43 sim bridge
(
  export ROS_DOMAIN_ID=42
  export PYTHONPATH="$RUNTIME_PYTHONPATH:$PYTHONPATH"
  exec python3 -m jcheng_runtime.node --ros-args \
    -p root:="$W" -p sim_bridge:=true -p robot:=piper_x \
    -p skill_allowed_models:="$MODEL_SHA" \
    -p evidence_path:="$OUT/runtime-evidence.jsonl"
) >"$OUT/runtime.log" 2>&1 &
RUNTIME_PID=$!
log "runtime started pid=$RUNTIME_PID"
if ! wait_log "$OUT/runtime.log" "runtime started" 30; then
  log "FATAL runtime did not start"; exit 1
fi
# Fast DDS discovery to the plant takes several seconds. Wait for the runtime
# state tap to report a *fresh* bridge sample instead of sleeping a fixed time;
# the safety supervisor only sees a fresh state once /sim/joint_states arrives.
if ! wait_fresh_state 42 40; then
  log "FATAL runtime state never became fresh on domain 42"
  stop "$RUNTIME_PID" runtime
  stop "$PLANT_PID" plant
  exit 1
fi
log "runtime state is fresh on domain 42"

# 3. reset the stale latch (if any), arm and take the arm lease
(
  export ROS_DOMAIN_ID=42
  export PYTHONPATH="$W/ros2_ws/src/jcheng_system_core:$PYTHONPATH"
  exec python3 "$HERE/arm_lease.py"
) >"$OUT/lease.log" 2>&1
LEASE_EXIT=$?
log "lease exit=$LEASE_EXIT"
grep -q 'lease: granted=True' "$OUT/lease.log" || { log "FATAL lease not granted"; exit 1; }

# 4. held-out frame feeder on domain 42
(
  export ROS_DOMAIN_ID=42
  export PYTHONPATH="$LEARN_PYTHONPATH:$PYTHONPATH"
  exec "$VENV/bin/python" "$HERE/frame_feeder.py"
) >"$OUT/feeder.log" 2>&1 &
FEEDER_PID=$!
log "feeder started pid=$FEEDER_PID"
if ! wait_log "$OUT/feeder.log" "preloaded" 180; then
  log "FATAL feeder did not preload"; exit 1
fi

# 5. learning inference node on domain 42 (formal checkpoint, CUDA)
(
  export ROS_DOMAIN_ID=42
  export PYTHONPATH="$LEARN_PYTHONPATH:$PYTHONPATH"
  exec "$VENV/bin/python" "$HERE/run_learning_node.py"
) >"$OUT/learning.log" 2>&1 &
LEARNING_PID=$!
log "learning started pid=$LEARNING_PID"
if ! wait_log "$OUT/learning.log" "published SkillIntent" 180; then
  log "FATAL no SkillIntent was published"; stop "$LEARNING_PID" learning; exit 1
fi
log "first SkillIntent published; running ${RUN_SECONDS}s"
sleep "$RUN_SECONDS"
log "runtime evidence lines: $(wc -l < "$OUT/runtime-evidence.jsonl" 2>/dev/null || echo 0)"

# 6. stop learning first (this exercises the shutdown path), then the feeders
stop "$LEARNING_PID" learning
stop "$FEEDER_PID" feeder
stop "$RUNTIME_PID" runtime
stop "$PLANT_PID" plant

{
  echo "learning_intents: $(grep -o 'seq=[0-9]*' "$OUT/learning.log" | tail -1)"
  echo "runtime_evidence_lines: $(wc -l < "$OUT/runtime-evidence.jsonl" 2>/dev/null || echo 0)"
  echo "learning_traceback: $(grep -c 'Traceback' "$OUT/learning.log")"
  echo "learning_stale_refusals: $(grep -c 'stale_observation' "$OUT/learning.log")"
  echo "learning_step_refusals: $(grep -c 'step_too_large' "$OUT/learning.log")"
} >"$OUT/summary.txt"
log "done"
