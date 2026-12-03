#!/usr/bin/env bash
# 此脚本只执行原生3D配置预检，不启动训练。
set -euo pipefail
# 根据脚本自身定位项目根，不依赖启动终端所在目录。
# 项目根目录是所有默认路径的计算基准。不能用当前终端工作目录代替项目目录，因为从服务器其他位置调用脚本时，当前工作目录会改变。通过 BASH_SOURCE 定位本脚本，再进入其父目录，得到真实项目根目录。这个变量同时影响共享数据、预训练、输出和日志位置；移动整个项目后，默认资源位置会随之变化。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 数据和预训练文件默认位于项目根上四级，支持环境变量覆盖，不修改共享资源。
# 公共数据集根目录，默认从项目根上溯四层后进入 data。配置中 ken_abdominal_ct 等相对路径会在这个根目录下解析。若你的服务器公共目录不在该位置，可在启动命令前显式赋值；不要复制一份数据到项目内，也不要让训练过程移动或删除公共数据。预检只核对文件布局，不证明患者级划分或医学内容有效。
export DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data}"
# 预训练资源根目录，默认从项目根上溯四级进入 pretrained_pth。它不是本次训练生成的分割模型权重目录。原始 Attention U-Net 本身没有强制 ImageNet 预训练编码器，未指定预训练时保留作者初始化。显式相对权重路径在此根解析，绝对路径保留；文件不存在立即报错，不应偷偷切换随机初始化。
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
# 原生三维配置文件，预检不覆盖它；实际配置写入独立实验目录。
# 原作者配置 JSON 的输入位置，默认选择 multi attention deep supervision 三维变体。训练尺寸、通道、类别、损失、优化器、学习率等均以配置及实际读取它们的 Python 代码为依据。不要通过简单改变 tensor_dim 使该原生网络冒充二维 Attention U-Net；配置预检不会覆盖源文件。
CONFIG="${CONFIG:-${PROJECT_DIR}/configs/config_unet_ct_multi_att_dsv.json}"
# 权重及运行配置目录与公共预训练目录分离，Python 根据核心超参数构建层级。
# 训练产物根目录，默认项目内 model_pth。native_run 根据数据集、模型变体、尺寸、batch、epoch、学习率、feature_scale、损失、类别数及权重衰减生成层级，再追加唯一时间标识。预检阶段只保存配置和预检记录，不生成已训练权重；正式训练需要使用相应有效配置。
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_DIR}/model_pth}"
# 日志和 PID 集中存放于项目根 logs/；每次启动使用独立名称，避免覆盖。
# 集中日志目录，默认项目根 logs，避免终端关闭导致日志丢失。每次运行使用 mktemp 分配独立文件名，PID 和退出码与日志同名配对。后台启动成功不代表任务成功，必须等待 exitcode 文件生成并核对实际内容。输出日志可能含服务器路径，请注意共享时脱敏。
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
  printf "[INFO] CONDA_BASE=%s\n[INFO] CONDA_ENV_PREFIX=%s\n[INFO] TOPN_ENABLED=%s\n[INFO] TOPN_SIZE=%s\n[INFO] TOPN_DICE_THRESHOLD=%s\n" "$CONDA_BASE" "$CONDA_ENV_PREFIX" "$TOPN_ENABLED" "$TOPN_SIZE" "$TOPN_DICE_THRESHOLD"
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
