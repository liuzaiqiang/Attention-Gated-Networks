#!/usr/bin/env bash
# 明确数据集和网络维度，按输入种子顺序串行执行。
set -Eeuo pipefail
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
WORKER=0
if [[ "${1:-}" == --worker ]]; then WORKER=1; shift; fi
if (( $# < 3 )); then
  echo 'Usage: bash sh/run_attention_queue.sh {synapse|acdc} {2d|3d} SEED [SEED ...]'
  echo '       CKPT=/path/weight.pth bash sh/run_attention_queue.sh {synapse|acdc} {2d|3d} test'
  exit 2
fi
DATASET="${1,,}"; DIM="${2,,}"; shift 2
[[ "$DATASET" == synapse || "$DATASET" == acdc ]] || { echo '[ERROR] Unknown dataset'; exit 2; }
[[ "$DIM" == 2d || "$DIM" == 3d ]] || { echo '[ERROR] Explicit 2d or 3d required'; exit 2; }
export RUN_MODE="${RUN_MODE:-preflight}"
export CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
export QUEUE_TEST_ENABLED="${QUEUE_TEST_ENABLED:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CONDA_BASE="${CONDA_BASE:-$(conda info --base)}"
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-$CONDA_BASE/envs/AttentionUNet}"
[[ "$CUDA_VISIBLE_DEVICES" =~ ^([0-9]+|GPU-[0-9a-fA-F-]+)$ ]] || { echo '[ERROR] specify one GPU'; exit 2; }
[[ "$RUN_MODE" =~ ^(preflight|smoke|train)$ && "$CONTINUE_ON_ERROR" =~ ^[01]$ && "$QUEUE_TEST_ENABLED" =~ ^[01]$ ]] || { echo '[ERROR] invalid queue flags'; exit 2; }
test -f "$CONDA_BASE/etc/profile.d/conda.sh"
test -x "$CONDA_ENV_PREFIX/bin/python"
if [[ "$1" == test ]]; then
  (( $# == 1 )) && [[ -n "${CKPT:-}" ]] || { echo '[ERROR] test requires exactly one CKPT'; exit 2; }
  export CKPT="$(realpath "$CKPT")"
  test -f "$CKPT"
else
  for seed in "$@"; do
    [[ "$seed" =~ ^[0-9]{1,10}$ ]] && (( 10#$seed <= 4294967295 )) || { echo "[ERROR] Invalid seed: $seed"; exit 2; }
  done
fi
command -v setsid >/dev/null
if (( WORKER == 0 )); then
  LOG_ROOT="${QUEUE_LOG_ROOT:-$PROJECT_DIR/logs}"
  mkdir -p "$LOG_ROOT"
  export QUEUE_DIR="$(mktemp -d "$(realpath "$LOG_ROOT")/attention_${DATASET}_${DIM}_$(date +%Y%m%d_%H%M%S)_XXXXXXXX")"
  nohup bash "$PROJECT_DIR/sh/run_attention_queue.sh" --worker "$DATASET" "$DIM" "$@" > "$QUEUE_DIR/queue.log" 2>&1 < /dev/null &
  echo "$!" > "$QUEUE_DIR/queue.pid"
  printf '[QUEUE STARTED] dataset=%s dim=%s PID=%s\nLOG=%s/queue.log\nSUMMARY=%s/summary.tsv\nSTATUS=%s/exitcode\n' "$DATASET" "$DIM" "$!" "$QUEUE_DIR" "$QUEUE_DIR" "$QUEUE_DIR"
  exit 0
fi
: "${QUEUE_DIR:?missing queue directory}"
ACTIVE_PID=""
trap 'rc=$?; printf "%s\n" "$rc" > "$QUEUE_DIR/exitcode"' EXIT
stop_queue() {
  trap '' TERM INT
  if [[ -n "$ACTIVE_PID" ]]; then
    kill -TERM -- "-$ACTIVE_PID" 2>/dev/null || kill -TERM "$ACTIVE_PID" 2>/dev/null || true
    wait "$ACTIVE_PID" 2>/dev/null || true
  fi
  echo "[QUEUE CANCELLED] exit=$1"
  exit "$1"
}
trap 'stop_queue 143' TERM
trap 'stop_queue 130' INT
set +u
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_PREFIX"
set -u
export PYTHONNOUSERSITE=1
PYTHON="$CONDA_ENV_PREFIX/bin/python"
printf 'task\tseed\tphase\texit_code\tlog\n' > "$QUEUE_DIR/summary.tsv"
echo "[ENV] CONDA_BASE=$CONDA_BASE CONDA_ENV_PREFIX=$CONDA_ENV_PREFIX GPU=$CUDA_VISIBLE_DEVICES"
launch() {
  local task="$1" seed="$2" phase="$3"; shift 3
  local log="$QUEUE_DIR/$task.log" rc=0
  export EXPERIMENT_LOG_FILE="$log" EXPERIMENT_PID_FILE="$QUEUE_DIR/$task.pid" EXPERIMENT_EXITCODE_FILE="$QUEUE_DIR/$task.exitcode"
  export ATTENTION_RUN_REF="$QUEUE_DIR/$task.run"
  echo "[TASK START] $task seed=$seed phase=$phase log=$log"
  setsid "$PYTHON" -u "$PROJECT_DIR/attention_experiment.py" "$phase" "$DATASET" "$DIM" "$@" > "$log" 2>&1 < /dev/null &
  ACTIVE_PID=$!
  printf '%s\n' "$ACTIVE_PID" > "$EXPERIMENT_PID_FILE"
  wait "$ACTIVE_PID" || rc=$?
  ACTIVE_PID=""
  if [[ "$phase" == test && -s "$ATTENTION_RUN_REF" ]]; then
    local output
    IFS= read -r output < "$ATTENTION_RUN_REF"
    if [[ -d "$output" ]]; then cp "$log" "$output/test.log" || rc=1; fi
  fi
  printf '%s\n' "$rc" > "$EXPERIMENT_EXITCODE_FILE"
  printf '%s\t%s\t%s\t%s\t%s\n' "$task" "$seed" "$phase" "$rc" "$log" >> "$QUEUE_DIR/summary.tsv"
  echo "[TASK END] $task exit=$rc"
  return "$rc"
}
if [[ "$1" == test ]]; then
  launch "manual_test_$(date +%Y%m%d_%H%M%S)" manual test --checkpoint "$CKPT"
  exit 0
fi
FAILED=0
INDEX=0
for seed in "$@"; do
  INDEX=$((INDEX+1))
  seed=$((10#$seed))
  task="$(printf '%03d_seed_%s_%s' "$INDEX" "$seed" "$(date +%Y%m%d_%H%M%S)")"
  rc=0
  launch "$task" "$seed" "$RUN_MODE" --seed "$seed" || rc=$?
  if (( rc == 0 )) && [[ "$RUN_MODE" == train && "$QUEUE_TEST_ENABLED" == 1 ]]; then
    if [[ ! -s "$QUEUE_DIR/$task.run" ]]; then
      rc=3
    else
      IFS= read -r run < "$QUEUE_DIR/$task.run"
      ckpt="$("$PYTHON" - "$run" <<'PY'
import json,sys
from pathlib import Path
run=Path(sys.argv[1])
c=json.loads((run/"config.json").read_text())
if c["dataset"]=="acdc":
    name="best.pth"
elif c["selection"]=="fixed":
    name="last.pth"
else:
    m=json.loads((run/"topn_manifest.json").read_text())
    name=m["entries"][0]["checkpoint"] if m["enabled"] else "best.pth"
if Path(name).name != name or not (run/name).is_file():
    raise FileNotFoundError(run/name)
print(run/name)
PY
)" || rc=$?
      if (( rc == 0 )); then
        launch "${task}_test" "$seed" test --checkpoint "$ckpt" || rc=$?
      fi
    fi
  fi
  if (( rc != 0 )); then
    FAILED=1
    echo "[SEED FAILED] seed=$seed rc=$rc"
    [[ "$CONTINUE_ON_ERROR" == 1 ]] || exit "$rc"
  fi
done
echo "[QUEUE FINISHED] failed=$FAILED"
exit "$FAILED"
