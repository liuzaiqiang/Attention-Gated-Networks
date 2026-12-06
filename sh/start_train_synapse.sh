#!/usr/bin/env bash
# Synapse 唯一 TopN 训练入口；原生3D/其他数据集不使用这些参数。
set -euo pipefail
# 默认仍为后台启动；队列内部使用 --queue-wait，确保 wait 等到实际训练任务结束。
WAIT_FOR_TRAIN=0
if [[ "${1:-}" == --queue-wait ]]; then WAIT_FOR_TRAIN=1; shift; fi
if (( $# != 0 )); then echo '[ERROR] Unexpected arguments' >&2; exit 2; fi
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 不同服务器只需修改这两个路径，运行前自动激活指定环境，不回退到系统解释器。
CONDA_BASE="${CONDA_BASE:-$(conda info --base)}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-${CONDA_BASE}/envs/AttentionUNet}"
test -f "${CONDA_BASE}/etc/profile.d/conda.sh"
test -x "${CONDA_ENV_PREFIX}/bin/python"
set +u
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_PREFIX}"
set -u
export PYTHONNOUSERSITE=1 CONDA_BASE CONDA_ENV_PREFIX
PYTHON_BIN="${CONDA_ENV_PREFIX}/bin/python"
# 公共数据与预训练默认项目根上四级；此变体原作者随机初始化，不加载 ImageNet 权重。
export DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data}"
export PRETRAINED_DIR="${PRETRAINED_DIR:-${PROJECT_DIR}/../../../../pretrained_pth}"
SYNAPSE_ROOT="${SYNAPSE_ROOT:-${DATA_ROOT}/Synapse}"
LIST_DIR="${LIST_DIR:-${SYNAPSE_ROOT}/lists/lists_Synapse}"
TRAIN_ROOT="${TRAIN_ROOT:-${SYNAPSE_ROOT}/train_npz}"
VOLUME_ROOT="${VOLUME_ROOT:-${SYNAPSE_ROOT}/test_vol_h5}"
# 原作者3D配置的学习率、batch、epoch、宽度、衰减移植到二维；224 是统一 Synapse 比较尺寸。
IMG_SIZE="${IMG_SIZE:-224}"
BATCH_SIZE="${BATCH_SIZE:-2}"
MAX_EPOCHS="${MAX_EPOCHS:-1000}"
BASE_LR="${BASE_LR:-0.0001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.000001}"
LR_DECAY_ITERS="${LR_DECAY_ITERS:-250}"
FEATURE_SCALE="${FEATURE_SCALE:-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEED="${SEED:-1234}"
if [[ ! "$SEED" =~ ^[0-9]{1,10}$ ]] || (( 10#$SEED > 4294967295 )); then echo '[ERROR] Invalid seed' >&2; exit 2; fi
SEED=$((10#$SEED))
export SEED RUN_PURPOSE="${RUN_PURPOSE:-unspecified}"
# 只有 Synapse 启用这组动态排行榜参数；开关关闭仅保存严格刷新 Dice 的 best.pth。
SYNAPSE_TOPK_ENABLED="${SYNAPSE_TOPK_ENABLED:-1}"
SYNAPSE_TOPK_SIZE="${SYNAPSE_TOPK_SIZE:-6}"
# Dice 百分比门槛，默认0不预设模型性能；84.10表示84.10%，不是0.841。
SYNAPSE_TOPK_DICE_THRESHOLD="${SYNAPSE_TOPK_DICE_THRESHOLD:-0}"
# 当前尚无真实GPU/数据验收，默认仅预检；明确设 train 才开始长训练。
SAVE_LAST="${SAVE_LAST:-0}"
RUN_MODE="${RUN_MODE:-preflight}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_DIR}/model_pth}"
LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/logs}"
cd "${PROJECT_DIR}"
mkdir -p "${LOG_DIR}"
LOG_FILE="$(mktemp "${LOG_DIR}/synapse_seed_${SEED}_$(date +%Y%m%d_%H%M%S)_XXXXXXXX.log")"
STATUS_FILE="${LOG_FILE%.log}.exitcode"
# 把日志、PID、退出码绝对路径传给 Python，权重目录元数据可以反向找到原始日志。
export EXPERIMENT_LOG_FILE="$(realpath "$LOG_FILE")"
export EXPERIMENT_PID_FILE="${EXPERIMENT_LOG_FILE%.log}.pid"
export EXPERIMENT_EXITCODE_FILE="${EXPERIMENT_LOG_FILE%.log}.exitcode"
# 仅队列内部传递本次日志的确切路径，不扫描历史日志或猜测最新权重。
if (( WAIT_FOR_TRAIN )) && [[ -n "${QUEUE_TRAIN_LOG_REF:-}" ]]; then
  printf '%s\n' "$LOG_FILE" > "$QUEUE_TRAIN_LOG_REF"
fi
ARGS=(--data-root "${SYNAPSE_ROOT}" --list-dir "${LIST_DIR}" --train-root "${TRAIN_ROOT}"
      --volume-root "${VOLUME_ROOT}" --output-root "${OUTPUT_ROOT}" --img-size "${IMG_SIZE}"
      --batch-size "${BATCH_SIZE}" --epochs "${MAX_EPOCHS}" --lr "${BASE_LR}"
      --weight-decay "${WEIGHT_DECAY}" --lr-decay-iters "${LR_DECAY_ITERS}"
      --feature-scale "${FEATURE_SCALE}" --num-workers "${NUM_WORKERS}" --seed "${SEED}"
      --synapse-topk-enabled "${SYNAPSE_TOPK_ENABLED}" --synapse-topk-size "${SYNAPSE_TOPK_SIZE}"
      --synapse-topk-dice-threshold "${SYNAPSE_TOPK_DICE_THRESHOLD}" --save-last "${SAVE_LAST}" --mode "${RUN_MODE}")
nohup bash -c '
  status="$1"; shift
  trap '\''rc=$?; printf "%s\n" "$rc" > "$status"'\'' EXIT
  trap '\''exit 143'\'' TERM
  printf "[INFO] CONDA_BASE=%s\n[INFO] CONDA_ENV_PREFIX=%s\n" "$CONDA_BASE" "$CONDA_ENV_PREFIX"
  printf "[INFO] SEED=%s\n[INFO] RUN_PURPOSE=%s\n" "$SEED" "$RUN_PURPOSE"
  printf "[INFO] command:"; printf " %q" "$@"; printf "\n"
  "$@"
  rc=$?
  exit "$rc"
' bash "${STATUS_FILE}" "${PYTHON_BIN}" -u train_synapse.py "${ARGS[@]}" >> "${LOG_FILE}" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "${PID}" > "${LOG_FILE%.log}.pid"
printf '[STARTED] PID=%s\nLOG=%s\nSTATUS=%s\n' "${PID}" "${LOG_FILE}" "${STATUS_FILE}"
# 队列等待本脚本真正启动的 nohup 子进程；单次手动调用不阻塞终端。
if (( WAIT_FOR_TRAIN )); then
  if wait "$PID"; then exit 0; else exit "$?"; fi
fi
