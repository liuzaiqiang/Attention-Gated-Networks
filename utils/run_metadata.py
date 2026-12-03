"""实验溯源：只读取配置和运行环境，不改变随机数、模型、优化器或数据。"""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def command_result(args, cwd=None):
    # 外部环境查询失败只记录原因，不因缺少 git 或 nvidia-smi 中断训练。
    try:
        result = subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, timeout=5, check=False)
        return {'returncode': result.returncode, 'stdout': result.stdout.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'error': type(exc).__name__}


def collect_runtime(project, torch_module=None):
    # 只采集白名单变量，不转储整个环境，避免记录密钥、令牌等无关信息。
    keys = ('CONDA_BASE', 'CONDA_ENV_PREFIX', 'CONDA_PREFIX', 'CUDA_VISIBLE_DEVICES',
            'DATA_ROOT', 'PRETRAINED_DIR', 'OUTPUT_ROOT', 'RUN_PURPOSE', 'QUEUE_DIR',
            'QUEUE_TRAIN_LOG_REF', 'EXPERIMENT_LOG_FILE', 'EXPERIMENT_PID_FILE',
            'EXPERIMENT_EXITCODE_FILE', 'PYTHONNOUSERSITE', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')
    packages = {}
    for name in ('torch', 'torchvision', 'numpy', 'scipy', 'h5py', 'nibabel', 'scikit-image',
                 'scikit-learn', 'torchsample', 'tqdm', 'visdom', 'thop', 'medpy'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    info = {'captured_at': datetime.now().astimezone().isoformat(timespec='seconds'),
            'host': platform.node(), 'platform': platform.platform(), 'python': sys.version,
            'executable': sys.executable, 'pid': os.getpid(), 'cwd': os.getcwd(),
            'project': str(Path(project).resolve()), 'argv': list(sys.argv),
            'environment': {key: os.environ.get(key) for key in keys}, 'packages': packages,
            'git': {'commit': command_result(['git', 'rev-parse', 'HEAD'], project),
                    'branch': command_result(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], project),
                    'status': command_result(['git', 'status', '--porcelain', '--untracked-files=normal'], project)},
            'nvidia_smi': command_result(['nvidia-smi', '--query-gpu=index,name,uuid,driver_version,memory.total', '--format=csv,noheader'])}
    if torch_module is not None:
        t = torch_module
        runtime = {'version': str(t.__version__), 'cuda_build': t.version.cuda,
                   'cudnn_version': t.backends.cudnn.version(),
                   'cudnn_benchmark': bool(t.backends.cudnn.benchmark),
                   'cudnn_deterministic': bool(t.backends.cudnn.deterministic),
                   'deterministic_algorithms': t.are_deterministic_algorithms_enabled(),
                   'cuda_available': t.cuda.is_available(), 'devices': []}
        if runtime['cuda_available']:
            for i in range(t.cuda.device_count()):
                prop = t.cuda.get_device_properties(i)
                runtime['devices'].append({'logical_index': i, 'name': prop.name,
                                           'total_memory_bytes': prop.total_memory,
                                           'compute_capability': [prop.major, prop.minor]})
        info['torch_runtime'] = runtime
    return info


def model_info(net):
    parameters = list(net.parameters())
    return {'class': type(net).__name__, 'module': type(net).__module__,
            'parameters_total': sum(p.numel() for p in parameters),
            'parameters_trainable': sum(p.numel() for p in parameters if p.requires_grad),
            'device': str(parameters[0].device) if parameters else None,
            'dtype': str(parameters[0].dtype) if parameters else None}


def optimizer_info(optimizer, scheduler):
    # 参数组剔除 tensor 参数本身，只保存真正的优化超参数。
    return {'optimizer': type(optimizer).__name__,
            'param_groups': [{k: v for k, v in group.items() if k != 'params'}
                             for group in optimizer.param_groups],
            'scheduler': type(scheduler).__name__, 'scheduler_state': scheduler.state_dict()}


def write_metadata(path, payload, label):
    # 原子发布，完整 JSON 同时打印到已有日志；失败应显式报错而不是无声漏记。
    path = Path(path)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str) + '\n'
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)
    print('[' + label + '] ' + str(path) + '\n' + text, flush=True)
