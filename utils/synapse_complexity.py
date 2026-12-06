"""原作者未提供 Synapse 2D profiler；使用 EMCAD 同版 THOP，独立 CPU 副本，避免修改训练网络或 RNG。"""
import copy
import torch
from thop import profile

def complexity(net,size):
    model=copy.deepcopy(net).cpu().eval()
    params=sum(p.numel() for p in net.parameters())
    trainable=sum(p.numel() for p in net.parameters() if p.requires_grad)
    x=torch.zeros(1,1,size,size,dtype=next(model.parameters()).dtype)
    with torch.no_grad():
        macs,thop_params=profile(model,inputs=(x,),verbose=False)
    return dict(input_shape=list(x.shape),dtype=str(x.dtype),registered_params=params,
                trainable_params=trainable,frozen_params=params-trainable,
                thop_params=int(thop_params),thop_macs=float(macs),
                convention="THOP raw MAC count; not doubled; full model incl final heads",
                limitations="functional interpolation, arithmetic and unsupported custom operations may be omitted")
