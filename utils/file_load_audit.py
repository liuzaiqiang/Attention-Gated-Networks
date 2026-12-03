"""只记录真实文件读取结果；成功去重、失败始终打印并重新抛出。"""
from contextlib import contextmanager
import json
import multiprocessing
import os
from pathlib import Path
from datetime import datetime

_SEEN = set()


def new_load_flag():
    """同一 Dataset 的多个 worker 及后续 epoch 共用首次成功标志。"""
    return multiprocessing.Value("b", 0)


def emit(status, kind, path, **details):
    record = {"time": datetime.now().astimezone().isoformat(timespec="seconds"),
              "kind": kind, "path": str(Path(path).expanduser().absolute()) if path is not None else None,
              "pid": os.getpid(), **details}
    print("[FILE_LOAD_" + status + "] " + json.dumps(record, ensure_ascii=False, default=str), flush=True)


@contextmanager
def audit_load(kind, path, flag=None, **details):
    """只有 with 内所有读取/解析/必要校验成功后才报告成功。
    flag 用于高频样本，只在整个 Dataset 第一次成功时输出；否则按类型和路径去重。
    异常不去重、不吞掉、不重新加载。
    """
    try:
        yield details
    except Exception as exc:
        emit("FAILED", kind, path, error_type=type(exc).__name__, error=str(exc), **details)
        raise
    else:
        status = details.pop("audit_status", "OK")
        if flag is not None:
            with flag.get_lock():
                if not flag.value:
                    emit(status, kind, path, **details)
                    flag.value = 1
        else:
            key = (kind, str(Path(path).expanduser().absolute()), status)
            if key not in _SEEN:
                emit(status, kind, path, **details)
                _SEEN.add(key)


def read_json(path, kind="config_json"):
    with audit_load(kind, path):
        return json.loads(Path(path).read_text(encoding="utf-8"))


def load_weights(net, path, torch_module, strict=True, kind="checkpoint", **load_kwargs):
    """成功表示反序列化和 load_state_dict 都已经返回；保留调用方原加载参数。"""
    with audit_load(kind, path, strict=strict, map_location=str(load_kwargs.get("map_location"))) as info:
        state = torch_module.load(str(path), **load_kwargs)
        result = net.load_state_dict(state, strict=strict)
        info["missing_keys"] = list(result.missing_keys)
        info["unexpected_keys"] = list(result.unexpected_keys)
        info["matched_keys"] = len(set(net.state_dict()).intersection(state))
        if info["missing_keys"] or info["unexpected_keys"]:
            info["audit_status"] = "PARTIAL"
        info["file_bytes"] = Path(path).stat().st_size
    return result
