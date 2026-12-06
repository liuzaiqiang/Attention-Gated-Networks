#!/usr/bin/env bash
# 独立安装 Attention U-Net 兼容环境；默认后台运行，不改 base 或 EMCAD 环境。
set -Eeuo pipefail

# SCRIPT_PATH 用于 nohup 重新启动本文件，避免依赖 SSH 的当前工作目录。
# BASH_SOURCE 定位实际脚本；PROJECT_DIR 统一定位项目文件、依赖锁定文件和日志。
# 即使从其他项目目录调用此脚本，安装对象也不会改变。
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PROJECT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")/.." && pwd)"
# CONDA_BASE 可由调用者显式给定，也可从已经激活的 conda 查询；不得假设 /root/miniconda3。
# 必须在 nohup 前解析，避免后台非交互 Bash 不包含 conda shell 函数。
CONDA_BASE="${CONDA_BASE:-$(conda info --base)}"
if [[ -z "${CONDA_BASE}" ]]; then
  CONDA_BASE="$(conda info --base)"
fi
test -f "${CONDA_BASE}/etc/profile.d/conda.sh"
export CONDA_BASE
# ENV_NAME 默认 AttentionUNet，独立隔离依赖，不覆盖已存在的同名环境。
# 脚本对已存在环境直接退出，防止破坏正在训练的任务；失败留下的部分环境也不会自动删除。
export ENV_NAME="${ENV_NAME:-AttentionUNet}"
# 安装环境的完整路径可独立配置；安装器创建并激活该 prefix，不预先激活尚不存在的环境。
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-${CONDA_BASE}/envs/${ENV_NAME}}"
# Python 3.9 + torch 1.13.1/cu117 是针对 Ampere 与历史代码选定的兼容候选，而非原论文精确版本。
# 不安装最新 PyTorch，不强行匹配 EMCAD；安装后必须执行真实 GPU 前反向检查。
export PYTHON_VERSION="${PYTHON_VERSION:-3.9}"
# 镜像仅用于本次安装，不修改全局配置；CUDA wheel 单独从官方索引取，避免 CPU wheel。
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
export TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu117}"
# 日志位于项目根 logs；每次新建独立目录；后台安装退出码记录在 exitcode 文件。
LOG_ROOT="${INSTALL_LOG_ROOT:-${PROJECT_DIR}/logs}"
if [[ "${1:-}" != "--foreground" ]]; then
  mkdir -p "${LOG_ROOT}"
  RUN_LOG_DIR="$(mktemp -d "${LOG_ROOT}/install_AttentionUNet_$(date +%Y%m%d_%H%M%S)_XXXXXXXX")"
  export RUN_LOG_DIR
  nohup bash "${SCRIPT_PATH}" --foreground > "${RUN_LOG_DIR}/install.log" 2>&1 < /dev/null &
  printf '%s\n' "$!" > "${RUN_LOG_DIR}/installer.pid"
  printf '[STARTED] PID=%s\nLOG=%s/install.log\n' "$!" "${RUN_LOG_DIR}"
  exit 0
fi
shift
: "${RUN_LOG_DIR:?internal launcher requires RUN_LOG_DIR}"
trap 'rc=$?; printf "%s\n" "$rc" > "${RUN_LOG_DIR}/exitcode"; echo "[EXIT] $rc"' EXIT
cd "${PROJECT_DIR}"
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]]
command -v nvidia-smi
command -v git
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
# Conda 激活脚本可能引用未定义变量，因此只在激活阶段暂时关闭 nounset，恢复后再执行安装。
set +u
source "${CONDA_BASE}/etc/profile.d/conda.sh"
set -u
ENV_LIST="$(conda env list --json)"
if [[ -e "${CONDA_ENV_PREFIX}" ]] || "${CONDA_BASE}/bin/python" -c 'import json,sys,pathlib; sys.exit(0 if any(pathlib.Path(p).resolve()==pathlib.Path(sys.argv[2]).resolve() for p in json.loads(sys.argv[1])["envs"]) else 1)' "${ENV_LIST}" "${CONDA_ENV_PREFIX}"; then
  echo "[ERROR] existing environment: ${ENV_NAME}; not modified" >&2
  exit 2
fi
echo '[STEP 1] create isolated conda environment'
conda create -y --prefix "${CONDA_ENV_PREFIX}" "python=${PYTHON_VERSION}" pip
set +u
conda activate "${CONDA_ENV_PREFIX}"
set -u
unset PYTHONPATH PYTHONHOME PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_NO_INDEX PIP_CONSTRAINT PIP_REQUIREMENT
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg PIP_CONFIG_FILE=/dev/null
echo '[STEP 2] install pinned tools and CUDA wheels'
python -m pip install pip==23.3.2 setuptools==65.5.1 wheel==0.41.3
python -m pip install --index-url "${TORCH_INDEX_URL}" torch==1.13.1+cu117 torchvision==0.14.1+cu117
echo '[STEP 3] install scientific and author dependencies'
python -m pip install -r requirements-attentionunet.txt
# torchsample 同名 PyPI 包不是作者指定的历史库。固定作者 fork 的 commit，不追踪不断变化的 master。
python -m pip install --no-deps 'git+https://github.com/ozan-oktay/torchsample.git@2b2bcc414095b0d5f71bb5dd919f86d2cc1ea69e'
python -m pip install --no-deps -e .
python -m pip check
echo '[STEP 4] imports and actual CUDA attention network forward/backward'
python - <<'PY'
import torch, torchvision, numpy, scipy, cv2, nibabel, h5py, SimpleITK
import torchsample.transforms
from models.networks import get_network
from dataio.transformation import get_dataset_transformation
from models.layers.loss import SoftDiceLoss
assert torch.__version__ == '1.13.1+cu117', torch.__version__
assert torch.version.cuda == '11.7', torch.version.cuda
assert torch.cuda.is_available(), 'CUDA unavailable'
torch.cuda.set_device(0)
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.backends.cudnn.version())
net = get_network('unet_ct_multi_att_dsv', 4, in_channels=1, feature_scale=4,
                  tensor_dim='3D', nonlocal_mode='concatenation').cuda().train()
x = torch.randn(2,1,32,32,32,device='cuda')
y = torch.randint(0,4,(2,1,32,32,32),device='cuda')
opt = torch.optim.SGD(net.parameters(), lr=1e-4)
opt.zero_grad()
out = net(x)
assert tuple(out.shape) == (2,4,32,32,32), out.shape
loss = SoftDiceLoss(4)(out,y)
assert torch.isfinite(loss).item()
loss.backward()
assert any(p.grad is not None and torch.isfinite(p.grad).all().item() and p.grad.abs().sum().item()>0 for n,p in net.named_parameters() if 'attentionblock' in n)
opt.step()
torch.cuda.synchronize()
print('synthetic CUDA attention network forward/backward passed; real data not tested')
PY
python -m pip freeze > "${RUN_LOG_DIR}/pip-freeze.txt"
conda list --explicit > "${RUN_LOG_DIR}/conda-explicit.txt"
echo "[SUCCESS] conda activate ${CONDA_ENV_PREFIX}; real data acceptance still required"
