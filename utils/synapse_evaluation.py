"""Synapse 12病例只读推理：复用 EMCAD 指标的历史口径，尤其明确记录空类规则。"""
import os
from collections import OrderedDict
import numpy as np
import torch
from scipy.ndimage import zoom,binary_erosion,distance_transform_edt,generate_binary_structure
from utils.readonly_evaluation import readonly_evaluation
from utils.synapse_data import load_volume,CLASSES


def class_metrics(pred,gt,full):
    a,b=int(pred.sum()),int(gt.sum())
    # 为与指定 EMCAD utils/utils.py 一致，保留历史空类规则。
    # 注意：真值空而预测非空记1是不合理的历史约定，不能解释为医学上的正确分割。
    if not a or not b:
        score=float(a>0 and b==0)
        return [score,0.,score,0.] if full else [score]
    overlap=int(np.count_nonzero(pred & gt))
    dice=2.*overlap/(a+b)
    if not full:
        return [dice]
    structure=generate_binary_structure(gt.ndim,1)
    ps=pred ^ binary_erosion(pred,structure=structure,border_value=0)
    gs=gt ^ binary_erosion(gt,structure=structure,border_value=0)
    distances=np.concatenate((distance_transform_edt(~gs)[ps],distance_transform_edt(~ps)[gs]))
    return [dice,float(np.percentile(distances,95)),overlap/(a+b-overlap),float(distances.mean())]


def evaluate_synapse(net,root,names,size,full=False):
    if len(names)!=12 or len(set(names))!=12:
        raise ValueError("Evaluation requires exactly 12 unique cases")
    cases=[]
    device=next(net.parameters()).device
    # 不传优化器，不读取训练标签，不反传；同时验证参数和 BN buffer 字节一致。
    with readonly_evaluation(net):
        for name in names:
            image,label=load_volume(root,name)
            pred=np.zeros(label.shape,dtype=np.uint8)
            for i,plane in enumerate(image):
                h,w=plane.shape
                if (h,w)!=(size,size):
                    plane=zoom(plane,(size/h,size/w),order=3)
                x=torch.from_numpy(np.ascontiguousarray(plane,dtype=np.float32))[None,None].to(device)
                logits=net(x)
                if tuple(logits.shape)!=(1,9,size,size) or not torch.isfinite(logits).all().item():
                    raise ValueError("Invalid logits")
                out=logits.argmax(1)[0].cpu().numpy()
                if (h,w)!=(size,size):
                    out=zoom(out,(h/size,w/size),order=0)
                pred[i]=out
            metrics=[class_metrics(pred==i,label==i,full) for i in range(1,9)]
            row={"case":name,"per_class":metrics,"mean_metrics":np.mean(metrics,axis=0).tolist()}
            cases.append(row)
            print("[SYNAPSE EVAL]",row,flush=True)
    per_class=np.mean([x["per_class"] for x in cases],axis=0)
    overall=per_class.mean(axis=0)
    if not np.isfinite(overall).all():
        raise ValueError("Non-finite evaluation metrics")
    result={"mean_dice":float(overall[0]),"split":"test_vol","cases":12,
            "per_class":per_class.tolist(),"class_names":list(CLASSES),"per_case":cases,
            "empty_policy":"emcad_legacy","distance_unit":"voxel"}
    if full:
        result.update(mean_hd95=float(overall[1]),mean_iou=float(overall[2]),mean_asd=float(overall[3]))
    return result


def save_weights(net,path):
    state=net.state_dict()
    cpu=OrderedDict((k,v.detach().cpu()) for k,v in state.items())
    if hasattr(state,"_metadata"):
        cpu._metadata=state._metadata
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(cpu,tmp)
    os.replace(tmp,path)
