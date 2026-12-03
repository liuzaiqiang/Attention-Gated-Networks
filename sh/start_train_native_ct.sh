#!/usr/bin/env bash
# 原生3D CT训练启动器：用户明确调用才开始训练，当前工程尚未通过真实数据验收。
set -euo pipefail
# 项目根以脚本位置为准，避免调用者的当前目录影响资源和权重路径。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 共享数据与预训练目录默认上四级，训练输出另存本项目，不写入公共资源。
export DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data}"
export PRETRAINED_DIR="${PRETRAINED_DIR:-${PROJECT_DIR}/../../../../pretrained_pth}"
# 多服务器配置：CONDA_BASE 是 Conda 根目录；CONDA_ENV_PREFIX 是本模型环境的完整路径。
# 默认以用户给出的服务器为例，环境名改为当前模型 AttentionUNet 而非 transunet。
# 可在脚本前显式设置这两个变量，避免修改每台服务器的项目代码；不存在则立即报错，不回退到系统 Python。
CONDA_BASE="${CONDA_BASE-/home/mlf/anaconda3}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX-${CONDA_BASE}/envs/AttentionUNet}"
test -f "${CONDA_BASE}/etc/profile.d/conda.sh"
test -x "${CONDA_ENV_PREFIX}/bin/python"
set +u
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_PREFIX}"
set -u
export CONDA_BASE CONDA_ENV_PREFIX PYTHONNOUSERSITE=1
# 使用精确的环境解释器，nohup 子进程继承激活后的环境；不允许误用其他环境的 Python。
PYTHON_BIN="${CONDA_ENV_PREFIX}/bin/python"
# 动态榜单：1 启用 TopN，0 仅保存严格刷新验证 Dice 的 best.pth，不额外测试。
export TOPN_ENABLED="${TOPN_ENABLED:-1}"
# 动态榜单容量，默认参考 EMCAD Shell 的6；支持任意正整数，满榜后只允许严格超过末位。
export TOPN_SIZE="${TOPN_SIZE:-6}"
# 验证 Dice 百分比门槛，原生3D无可靠参考阈值故默认0；84.10 表示84.10%，不是0.841。
export TOPN_DICE_THRESHOLD="${TOPN_DICE_THRESHOLD:-0}"
# 原作者配置决定模型结构和超参数；可传独立配置，但不能把 3D 随意改成 2D。
CONFIG="${CONFIG:-${PROJECT_DIR}/configs/config_unet_ct_multi_att_dsv.json}"
# 训练 Python 入口将新实验保存到超参数分层目录；绝不覆盖既有 run。
export OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_DIR}/model_pth}"
# 选择可见物理卡，单卡建议设0或1；CUDA内部编号从0开始。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# 与参考 EMCAD 习惯一致，完整控制台日志统一位于根 logs 下。
LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/logs}"
# 必须明确同意启动尚未验收的原生训练，防止误点脚本即消耗长时间GPU资源。
if [[ "${ALLOW_UNVALIDATED_NATIVE_TRAIN:-0}" != 1 ]]; then
  echo '[BLOCKED] native 3D training has not passed real-data acceptance. Run preflight first.' >&2
  exit 2
fi
cd "${PROJECT_DIR}"
command -v "${PYTHON_BIN}" >/dev/null
test -s "${CONFIG}"
mkdir -p "${LOG_DIR}"
LOG_FILE="$(mktemp "${LOG_DIR}/train_native_ct_$(date +%Y%m%d_%H%M%S)_XXXXXXXX.log")"
STATUS_FILE="${LOG_FILE%.log}.exitcode"
# nohup 包装真实训练进程，日志保留退出码；启动成功不等于训练完成。
nohup bash -c '
  printf "[INFO] CONFIG=%s\n[INFO] DATA_ROOT=%s\n[INFO] PRETRAINED_DIR=%s\n[INFO] OUTPUT_ROOT=%s\n" "$2" "$DATA_ROOT" "$PRETRAINED_DIR" "$OUTPUT_ROOT"
  printf "[INFO] CONDA_BASE=%s\n[INFO] CONDA_ENV_PREFIX=%s\n[INFO] TOPN_ENABLED=%s\n[INFO] TOPN_SIZE=%s\n[INFO] TOPN_DICE_THRESHOLD=%s\n" "$CONDA_BASE" "$CONDA_ENV_PREFIX" "$TOPN_ENABLED" "$TOPN_SIZE" "$TOPN_DICE_THRESHOLD"
  "$1" -u train_segmentation.py -c "$2"
  rc=$?
  printf "%s\n" "$rc" > "$3"
  exit "$rc"
' bash "${PYTHON_BIN}" "${CONFIG}" "${STATUS_FILE}" >> "${LOG_FILE}" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "${LOG_FILE%.log}.pid"
printf '[STARTED] PID=%s\nLOG=%s\nSTATUS=%s\n' "$PID" "${LOG_FILE}" "${STATUS_FILE}"
