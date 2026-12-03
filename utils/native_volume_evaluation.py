"""原生3D NIfTI 的独立全体积评价；不是二维 Synapse 适配。
不裁掉原始病例边缘，固定 patch 以 50% 重叠进行滑窗，平均 logits 后恢复原尺寸。
训练增强及原作者损失不受影响。距离使用体素网格单位，与参考分支的默认单位一致。
"""
from itertools import product
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
from dataio.loader.utils import load_nifti_img
from utils.readonly_evaluation import readonly_evaluation


def starts(length, patch):
    if length < patch or patch < 1:
        raise ValueError("Invalid padded volume / patch")
    values = list(range(0, length - patch + 1, max(1, patch // 2)))
    if values[-1] != length - patch:
        values.append(length - patch)
    return values


def predict_volume(net, image, patch, scale_size, classes):
    if net.training or torch.is_grad_enabled():
        raise RuntimeError("Volume prediction requires eval + inference_mode")
    if image.ndim != 3 or len(patch) != 3 or any(p < 16 or p % 16 for p in patch):
        raise ValueError("Expected 3D input and positive patch dimensions divisible by 16")
    if len(scale_size) != 3:
        raise ValueError("Invalid scale_size")
    shape = image.shape
    target = tuple(max(n, p, s) for n, p, s in zip(shape, patch, scale_size))
    pads = tuple(((t-n)//2, t-n-(t-n)//2) for n,t in zip(shape,target))
    padded = np.pad(image.astype(np.float32), pads, mode="constant")
    # 原作者 NormalizeMedic：减整幅图均值后除标准差；扩展大体积时不裁去组织。
    padded -= padded.mean()
    std = float(padded.std())
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Non-finite or constant image")
    padded /= std
    logits = np.zeros((classes, *target), dtype=np.float32)
    counts = np.zeros(target, dtype=np.uint16)
    device = next(net.parameters()).device
    for origin in product(*(starts(n,p) for n,p in zip(target,patch))):
        region = tuple(slice(i,i+p) for i,p in zip(origin,patch))
        x = torch.from_numpy(np.ascontiguousarray(padded[region]))[None,None].to(device)
        out = net(x)
        if tuple(out.shape) != (1, classes, *patch) or not torch.isfinite(out).all().item():
            raise ValueError("Invalid logits shape or values")
        logits[(slice(None), *region)] += out[0].float().cpu().numpy()
        counts[region] += 1
    if not counts.min():
        raise RuntimeError("Uncovered voxel")
    # 每个体素所有类别共享相同计数，sum 与 mean 的 argmax 完全相同。
    region = tuple(slice(left,left+n) for (left,_),n in zip(pads,shape))
    return logits[(slice(None), *region)].argmax(axis=0)


def class_metrics(pred, gt, full):
    # 原生数据采用明确的空类规则，不沿用 EMCAD 将假阳性记为完美 Dice 的历史缺陷。
    a,b = int(pred.sum()), int(gt.sum())
    if a+b == 0:
        return [1.0,0.0,1.0,0.0] if full else [1.0]
    inter = int(np.count_nonzero(pred & gt))
    dice = 2.0*inter/(a+b)
    if not full:
        return [dice]
    iou = inter/(a+b-inter)
    if not a or not b:
        # 空表面真实 HD95 无定义；显式以图像对角线作为有限惩罚，日志标注规则。
        diagonal = float(np.linalg.norm(np.asarray(gt.shape,dtype=float)-1))
        return [dice,diagonal,iou,diagonal]
    structure = generate_binary_structure(gt.ndim,1)
    ps = pred ^ binary_erosion(pred,structure=structure,border_value=0)
    gs = gt ^ binary_erosion(gt,structure=structure,border_value=0)
    distances = np.concatenate((distance_transform_edt(~gs)[ps],distance_transform_edt(~ps)[gs]))
    return [dice,float(np.percentile(distances,95)),iou,float(distances.mean())]


def evaluate_native(net, root, split, patch, scale_size, classes, full=False):
    if split not in ("validation","test"):
        raise ValueError("Evaluation must not read training split")
    if classes < 2:
        raise ValueError("Expected background and foreground")
    image_dir, label_dir = Path(root)/split/"image", Path(root)/split/"label"
    names = sorted(p.name for p in image_dir.glob("*.nii.gz") if p.is_file())
    if not names or set(names) != {p.name for p in label_dir.glob("*.nii.gz") if p.is_file()}:
        raise ValueError("Empty or mismatched evaluation case lists")
    cases = []
    with readonly_evaluation(net):
        for name in names:
            image, imeta = load_nifti_img(str(image_dir/name), np.int16)
            label, lmeta = load_nifti_img(str(label_dir/name), np.float64)
            if image.shape != label.shape or not np.allclose(imeta["affine"],lmeta["affine"]):
                raise ValueError("Image/label grid mismatch: " + name)
            if not np.isfinite(label).all() or not np.equal(label,np.floor(label)).all() or label.min()<0 or label.max()>=classes:
                raise ValueError("Invalid label IDs: " + name)
            pred = predict_volume(net,image,tuple(patch),tuple(scale_size),classes)
            metrics = [class_metrics(pred==i,label==i,full) for i in range(1,classes)]
            row = {"case":name,"per_class":metrics,"mean_metrics":np.mean(metrics,axis=0).tolist()}
            cases.append(row)
            print("[EVAL]",split,row,flush=True)
    per_class = np.mean([row["per_class"] for row in cases],axis=0)
    overall = per_class.mean(axis=0)
    if not np.isfinite(overall).all():
        raise ValueError("Non-finite evaluation result")
    result = {"mean_dice":float(overall[0]),"split":split,"cases":len(cases),
              "per_class":per_class.tolist(),"per_case":cases,
              "empty_policy":"both_empty_perfect; one_empty_diagonal_penalty",
              "distance_unit":"voxel","inference":"3d_sliding_window_50pct_overlap"}
    if full:
        result.update(mean_hd95=float(overall[1]),mean_iou=float(overall[2]),mean_asd=float(overall[3]))
    return result


def save_weights(net,path):
    # 直接保存 CPU state_dict 副本；不像历史 save_network 那样原地移动训练网络的设备。
    import os
    from collections import OrderedDict
    state = net.state_dict()
    cpu = OrderedDict((key,value.detach().cpu()) for key,value in state.items())
    if hasattr(state,"_metadata"):
        cpu._metadata = state._metadata
    tmp = path.with_suffix(path.suffix+".tmp")
    torch.save(cpu,tmp)
    os.replace(tmp,path)
