"""公共资源路径：项目根目录上四级，与指定 EMCAD 参考分支一致。"""
from pathlib import Path
import os
from utils.file_load_audit import emit

PROJECT_ROOT = Path(__file__).resolve().parent
SHARED_ROOT = PROJECT_ROOT.joinpath("..", "..", "..", "..").resolve()
DEFAULT_DATA_DIR = SHARED_ROOT / "data"
DEFAULT_PRETRAINED_DIR = SHARED_ROOT / "pretrained_pth"


def resolve_data_path(value):
    """相对配置路径相对于共享数据根目录；显式绝对路径仍允许覆盖。"""
    root = Path(os.environ.get("DATA_ROOT", str(DEFAULT_DATA_DIR))).expanduser()
    path = Path(value).expanduser()
    path = (root / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.exists():
        emit("FAILED", "dataset_path", path, error="path does not exist")
        raise FileNotFoundError("Dataset path not found: {}".format(path))
    return path


def resolve_pretrained_path(value):
    """仅用于显式预训练文件，不改变训练产出的 checkpoint 目录。"""
    root = Path(os.environ.get("PRETRAINED_DIR", str(DEFAULT_PRETRAINED_DIR))).expanduser()
    path = Path(value).expanduser()
    path = (root / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_file():
        emit("FAILED", "explicit_model_weights", path, error="file does not exist")
        raise FileNotFoundError("Pretrained weight not found: {}".format(path))
    return path
