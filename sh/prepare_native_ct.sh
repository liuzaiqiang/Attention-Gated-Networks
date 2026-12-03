#!/usr/bin/env bash
# 此脚本仅做原生三维数据目录预检、实验目录预留与有效配置输出，不进行训练、推理或下载。
# Bash 严格模式使缺失变量、命令失败或管道失败显式中止，避免错误目录被误认为成功准备。
set -euo pipefail

# PROJECT_DIR 以脚本自身的位置定位仓库根目录，而不是依赖调用终端的当前工作目录。
# 因而在服务器上从其他位置执行本脚本也可以获得一致的共享数据根；不要把 sh 目录误当成项目根。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 默认共享资源位置与 EMCAD 指定参考版本一样，从项目根向上四级。
# 如实际服务器部署层级不同，可在调用前显式设置 DATA_ROOT 和 PRETRAINED_DIR。这里仅导出路径，不创建、不修改公共数据。
export DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data}"
export PRETRAINED_DIR="${PRETRAINED_DIR:-${PROJECT_DIR}/../../../../pretrained_pth}"
# PYTHON_BIN 使用已经激活的环境，避免脚本自动修改现有 EMCAD 环境或假设服务器的 Conda 安装路径。
# 若有独立的 Attention U-Net 环境，请先手动激活它，或者显式传入该环境中 Python 的绝对路径。
PYTHON_BIN="${PYTHON_BIN:-python}"
# CONFIG 是原作者三维注意力分割 JSON，预检不会改写该文件；真实生效配置将在独立 run 下生成。
# 不得仅把 tensor_dim 改成 2D 就当作 Synapse 或 ColonDB 的 Attention U-Net。
CONFIG="${CONFIG:-${PROJECT_DIR}/configs/config_unet_ct_multi_att_dsv.json}"
# OUTPUT_ROOT 只保存本项目的运行配置和未来训练权重，不属于共享预训练根目录。
# 将模型变体、尺寸、batch、epoch、学习率、feature_scale 与 loss 写入目录层级，便于追溯。
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_DIR}/model_pth}"
# 切换至项目根，确保模块解析一致。预检本身没有 torch、CUDA、NiBabel 等运行时依赖。
cd "${PROJECT_DIR}"
# 输出路径采用标准输出；只有检查通过才预留目录，冲突时自动追加编号，避免覆盖已有结果。
# 本检查不能验证 NIfTI 内容、患者级独立性、GPU 兼容性或模型运行正确性。
exec "${PYTHON_BIN}" native_run.py --config "${CONFIG}" --output-root "${OUTPUT_ROOT}"
