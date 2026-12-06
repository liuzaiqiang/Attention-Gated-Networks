#!/usr/bin/env bash
# 单次 Synapse 独立测试；默认 nohup 后台，队列内部 --queue-wait 等待真实测试结束。
set -euo pipefail
WAIT_FOR_TEST=0
if [[ "${1:-}" == --queue-wait ]]; then WAIT_FOR_TEST=1; shift; fi
if (( $# != 0 )); then echo '[ERROR] Unexpected arguments' >&2; exit 2; fi
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 两个 Conda 路径独立配置；不允许回退系统 Python。
CONDA_BASE="${CONDA_BASE:-$(conda info --base)}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-${CONDA_BASE}/envs/AttentionUNet}"
test -f "${CONDA_BASE}/etc/profile.d/conda.sh"
test -x "${CONDA_ENV_PREFIX}/bin/python"
set +u
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_PREFIX}"
set -u
export CONDA_BASE CONDA_ENV_PREFIX PYTHONNOUSERSITE=1
PYTHON_BIN="${CONDA_ENV_PREFIX}/bin/python"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# 手动测试必须指定 CKPT；队列内部传入本次训练的确切 TEST_RUN_DIR，由 manifest 选排名第一。
CKPT="${CKPT:-}"
TEST_RUN_DIR="${TEST_RUN_DIR:-}"
ARGS=(--save-png "${SAVE_PNG:-1}" --research-diagnostics "${RESEARCH_DIAGNOSTICS:-1}")
if [[ -n "$CKPT" && -z "$TEST_RUN_DIR" ]]; then
  # 由后台 Python 实际验证文件并在日志记录失败；不在日志创建前静默退出。
  ARGS+=(--checkpoint "$(realpath -m "$CKPT")")
elif [[ -z "$CKPT" && -n "$TEST_RUN_DIR" && "$WAIT_FOR_TEST" == 1 ]]; then
  test -d "$TEST_RUN_DIR"
  ARGS+=(--run-dir "$(realpath "$TEST_RUN_DIR")")
else
  echo '[ERROR] Set CKPT=/absolute/path/to/checkpoint.pth (queue uses TEST_RUN_DIR internally)' >&2
  exit 2
fi
# 默认从权重相邻 config.json 恢复模型、尺寸和数据路径；允许明确覆盖数据位置，不改变划分名单。
if [[ -n "${TRAIN_CONFIG:-}" ]]; then ARGS+=(--train-config "$(realpath -m "$TRAIN_CONFIG")"); fi
if [[ -n "${VOLUME_ROOT:-}" ]]; then ARGS+=(--volume-root "$(realpath "$VOLUME_ROOT")"); fi
if [[ -n "${LIST_DIR:-}" ]]; then ARGS+=(--list-dir "$(realpath "$LIST_DIR")"); fi
if (( WAIT_FOR_TEST )); then ARGS+=(--expected-seed "${SEED:?queue seed required}"); fi
export RUN_PURPOSE="${RUN_PURPOSE:-unspecified}"
LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/logs}"
mkdir -p "$LOG_DIR"
LOG_DIR="$(realpath "$LOG_DIR")"
LOG_FILE="$(mktemp "$LOG_DIR/test_synapse_seed_${SEED:-manual}_$(date +%Y%m%d_%H%M%S)_XXXXXXXX.log")"
STATUS_FILE="${LOG_FILE%.log}.exitcode"
# 把日志、PID、退出码绝对路径传给 Python，权重目录元数据可以反向找到原始日志。
export EXPERIMENT_LOG_FILE="$(realpath "$LOG_FILE")"
export EXPERIMENT_PID_FILE="${EXPERIMENT_LOG_FILE%.log}.pid"
export EXPERIMENT_EXITCODE_FILE="${EXPERIMENT_LOG_FILE%.log}.exitcode"
cd "$PROJECT_DIR"
nohup bash -c '
  status="$1"; shift
  trap '\''rc=$?; printf "%s\n" "$rc" > "$status"'\'' EXIT
  trap '\''exit 143'\'' TERM
  printf "[INFO] CONDA_BASE=%s\n[INFO] CONDA_ENV_PREFIX=%s\n" "$CONDA_BASE" "$CONDA_ENV_PREFIX"
  printf "[INFO] command:"; printf " %q" "$@"; printf "\n"
  "$@"
  exit "$?"
' bash "$STATUS_FILE" "$PYTHON_BIN" -u test_synapse.py "${ARGS[@]}" >> "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "${LOG_FILE%.log}.pid"
printf '[STARTED TEST] PID=%s\nLOG=%s\nSTATUS=%s\n' "$PID" "$LOG_FILE" "$STATUS_FILE"
if (( WAIT_FOR_TEST )); then
  if wait "$PID"; then exit 0; else exit "$?"; fi
fi
