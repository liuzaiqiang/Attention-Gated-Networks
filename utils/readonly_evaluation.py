"""评估期间固定参数及所有注册缓冲区，结束后恢复各子模块原来的模式。"""
from contextlib import contextmanager
import hashlib
import torch


def state_digest(net):
    # 逐张量转到 CPU 并按原始字节哈希，包含参数和非持久化 buffer；
    # 不保存 GPU 全模型副本，不把 BatchNorm 的运行均值/方差漏掉。
    digest = hashlib.sha256()
    for kind, items in (("parameter", net.named_parameters()), ("buffer", net.named_buffers())):
        for name, tensor in items:
            value = tensor.detach().cpu().contiguous()
            digest.update(repr((kind, name, str(value.dtype), tuple(value.shape))).encode("utf-8"))
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def readonly_evaluation(net):
    previous = [(module, module.training) for module in net.modules()]
    before = state_digest(net)
    net.eval()
    try:
        # 不接收 optimizer，不反向传播，不创建训练计算图；禁止测试时训练或 BN 更新。
        with torch.inference_mode():
            yield
    finally:
        try:
            if state_digest(net) != before:
                raise RuntimeError("EVALUATION MUTATED PARAMETERS OR BUFFERS: abort training")
            print("[EVAL_READONLY PASS] parameters_and_buffers_sha256=" + before, flush=True)
        finally:
            for module, mode in previous:
                module.training = mode
