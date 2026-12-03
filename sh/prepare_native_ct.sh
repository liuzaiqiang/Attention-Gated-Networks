#!/usr/bin/env bash
# 此脚本只执行原生3D配置预检，不启动训练。
set -euo pipefail
# 根据脚本自身定位项目根，不依赖启动终端所在目录。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 数据和预训练文件默认位于项目根上四级，支持环境变量覆盖，不修改共享资源。
export DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data}"
export PRETRAINED_DIR="${PRETRAINED_DIR:-${PROJECT_DIR}/../../../../pretrained_pth}"
# 使用已激活环境的解释器，不擅自修改 Conda 环境；允许指定绝对路径。
PYTHON_BIN="${PYTHON_BIN:-python}"
# 原生三维配置文件，预检不覆盖它；实际配置写入独立实验目录。
CONFIG="${CONFIG:-${PROJECT_DIR}/configs/config_unet_ct_multi_att_dsv.json}"
# 权重及运行配置目录与公共预训练目录分离，Python 根据核心超参数构建层级。
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_DIR}/model_pth}"
# 日志和 PID 集中存放于项目根 logs/；每次启动使用独立名称，避免覆盖。
LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/logs}"
cd "${PROJECT_DIR}"
command -v "${PYTHON_BIN}" >/dev/null
command -v nohup >/dev/null
mkdir -p "${LOG_DIR}"
LOG_FILE="$(mktemp "${LOG_DIR}/prepare_native_ct_$(date +%Y%m%d_%H%M%S)_XXXXXXXX.log")"
PID_FILE="${LOG_FILE%.log}.pid"
STATUS_FILE="${LOG_FILE%.log}.exitcode"
# 通过位置参数传递路径，不拼接命令字符串；子进程继承 DATA_ROOT 和 PRETRAINED_DIR。
# 包装进程记录 Python 的真实退出码，日志中包含完整配置与标准输出、标准错误。
# nohup 忽略挂断信号，stdin 指向 /dev/null，后台进程不依赖 SSH 会话。
nohup bash -c '
  printf "[INFO] DATA_ROOT=%s\n[INFO] PRETRAINED_DIR=%s\n[INFO] PYTHON_BIN=%s\n[INFO] CONFIG=%s\n[INFO] OUTPUT_ROOT=%s\n" "$DATA_ROOT" "$PRETRAINED_DIR" "$1" "$2" "$3"
  "$1" -u native_run.py --config "$2" --output-root "$3"
  rc=$?
  printf "%s\n" "$rc" > "$4"
  printf "[INFO] exit_code=%s\n" "$rc"
  exit "$rc"
' bash "${PYTHON_BIN}" "${CONFIG}" "${OUTPUT_ROOT}" "${STATUS_FILE}" >> "${LOG_FILE}" 2>&1 < /dev/null &
# $! 是本次后台包装进程的 PID，不是 GPU 训练进程的 PID；退出码文件出现才表示程序正常完成退出记录。
PID=$!
printf '%s\n' "${PID}" > "${PID_FILE}"
printf '[INFO] launched PID=%s\n[INFO] LOG_FILE=%s\n[INFO] PID_FILE=%s\n[INFO] STATUS_FILE=%s\n' "${PID}" "${LOG_FILE}" "${PID_FILE}" "${STATUS_FILE}"
