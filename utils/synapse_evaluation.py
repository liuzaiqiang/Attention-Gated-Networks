"""Synapse 12病例只读推理：复用 EMCAD 指标的历史口径，尤其明确记录空类规则。"""
import os
import time
from collections import OrderedDict
import numpy as np
import torch
from scipy.ndimage import zoom,binary_erosion,distance_transform_edt,generate_binary_structure
from utils.readonly_evaluation import readonly_evaluation
from utils.synapse_data import load_volume,CLASSES
from utils.synapse_surface import surface_metrics
from research_diagnostics import case_matrices,counts_from_matrix,pooled_author_metrics,Confidence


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
    hd95,assd=surface_metrics(pred,gt)
    return [dice,hd95,overlap/(a+b-overlap),assd]


def evaluate_synapse(net,root,names,size,full=False,output=None,save_png=True,research_report=None):
    if len(names)!=12 or len(set(names))!=12:
        raise ValueError("Evaluation requires exactly 12 unique cases")
    cases=[]
    forward_seconds=0.0
    measured_slices=0
    seen_slices=0
    start=time.perf_counter()
    device=next(net.parameters()).device
    # 不传优化器，不读取训练标签，不反传；同时验证参数和 BN buffer 字节一致。
    with readonly_evaluation(net):
        for name in names:
            image,label=load_volume(root,name)
            pred=np.zeros(label.shape,dtype=np.uint8)
            confidence=Confidence(9) if research_report is not None else None
            for i,plane in enumerate(image):
                h,w=plane.shape
                if (h,w)!=(size,size):
                    plane=zoom(plane,(size/h,size/w),order=3)
                x=torch.from_numpy(np.ascontiguousarray(plane,dtype=np.float32))[None,None].to(device)
                if output is not None:
                    if device.type=='cuda': torch.cuda.synchronize(device)
                    t0=time.perf_counter()
                logits=net(x)
                if output is not None:
                    if device.type=='cuda': torch.cuda.synchronize(device)
                    if seen_slices>=5:
                        forward_seconds+=time.perf_counter()-t0
                        measured_slices+=1
                    seen_slices+=1
                if tuple(logits.shape)!=(1,9,size,size) or not torch.isfinite(logits).all().item():
                    raise ValueError("Invalid logits")
                out=logits.argmax(1)[0].cpu().numpy()
                if (h,w)!=(size,size):
                    out=zoom(out,(h/size,w/size),order=0)
                pred[i]=out
                if confidence is not None:
                    conf=logits.softmax(1).amax(1)[0].cpu().numpy()
                    if (h,w)!=(size,size):
                        conf=zoom(conf,(h/size,w/size),order=0)
                    confidence.add(out,label[i],conf)
            if research_report is not None:
                matrices=case_matrices(pred,label,9)
                metrics,diagnostics=[],[]
                for k in range(1,9):
                    values,extra=pooled_author_metrics(pred==k,label==k,counts_from_matrix(matrices[0],k))
                    metrics.append(list(values))
                    diagnostics.append(dict(dice=values[0],hd95=values[1],surface_diagnostics=extra))
                research_report.add_case(name,pred,label,diagnostics,matrices=matrices,confidence=confidence)
            else:
                metrics=[class_metrics(pred==i,label==i,full) for i in range(1,9)]
            if output is not None:
                from utils.synapse_export import save_case
                save_case(output,name,image,label,pred,save_png=save_png)
            row={"case":name,"per_class":metrics,"mean_metrics":np.mean(metrics,axis=0).tolist()}
            cases.append(row)
            if full:
                print("[SYNAPSE CASE MEAN]",name,row["mean_metrics"],flush=True)
                for organ,values in zip(CLASSES,metrics):
                    print("[SYNAPSE CASE ORGAN]",name,organ,values,flush=True)
    per_class=np.mean([x["per_class"] for x in cases],axis=0)
    overall=per_class.mean(axis=0)
    if not np.isfinite(overall).all():
        raise ValueError("Non-finite evaluation metrics")
    result={"mean_dice":float(overall[0]),"split":"test_vol","cases":12,
            "per_class":per_class.tolist(),"class_names":list(CLASSES),"per_case":cases,
            "empty_policy":"emcad_legacy","distance_unit":"voxel"}
    if full:
        result.update(mean_hd95=float(overall[1]),mean_iou=float(overall[2]),mean_asd=float(overall[3]))
        for organ,values in zip(CLASSES,per_class):
            print("[SYNAPSE ORGAN MEAN]",organ,values.tolist(),flush=True)
        print("[SYNAPSE OVERALL] dice hd95 iou assd",overall.tolist(),flush=True)
    if output is not None:
        result['timing']={'forward_seconds':forward_seconds,'measured_slices':measured_slices,'warmup_slices_excluded':min(seen_slices,5),'forward_ms_per_slice':1000*forward_seconds/measured_slices if measured_slices else None,'forward_fps':measured_slices/forward_seconds if forward_seconds>0 else None,'evaluation_export_seconds':time.perf_counter()-start}
        print('[TEST TIMING]',result['timing'],flush=True)
    return result


def save_weights(net,path):
    state=net.state_dict()
    cpu=OrderedDict((k,v.detach().cpu()) for k,v in state.items())
    if hasattr(state,"_metadata"):
        cpu._metadata=state._metadata
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(cpu,tmp)
    os.replace(tmp,path)
