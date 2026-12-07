"""显式选择 2D 工程适配或作者原生 3D Multi-Attention DSV；共享实验管理，不共享权重。"""
import argparse
import copy
import json
import math
import os
import random
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.ndimage import zoom
from project_paths import PROJECT_ROOT, DEFAULT_DATA_DIR
from models.synapse_attention_unet import SynapseAttentionUNet, author_dice_loss
from models.networks.unet_CT_multi_att_dsv_3D import unet_CT_multi_att_dsv_3D
from utils.attention_dual_data import DataProtocol, resize_plane
from utils.file_load_audit import emit, read_json, load_weights
from utils.readonly_evaluation import readonly_evaluation
from utils.run_metadata import collect_runtime, model_info, optimizer_info, sha256_file, write_metadata
from utils.synapse_evaluation import class_metrics, save_weights
from utils.topn_selection import TopN, candidate_name, atomic_json
from research_diagnostics import Report, write_csv, case_matrices, counts_from_matrix, pooled_author_metrics


def env(name, default, cast=str):
    return cast(os.environ.get(name, default))


def config(dataset, dim, seed):
    root = Path(env("SYNAPSE_ROOT" if dataset == "synapse" else "ACDC_ROOT",
                    Path(env("DATA_ROOT", DEFAULT_DATA_DIR)) / ("Synapse" if dataset == "synapse" else "ACDC"))).expanduser().resolve()
    resolve = lambda k, d: str(Path(env(k, d)).expanduser().resolve())
    c = dict(dataset=dataset, model_dim=dim, seed=seed, root=str(root),
             model_variant="2d_engineering_adaptation" if dim == "2d" else "author_native_3d_multi_att_dsv",
             list_dir=resolve("LIST_DIR", root / ("lists/lists_Synapse" if dataset == "synapse" else "lists_ACDC")),
             train_root=resolve("TRAIN_ROOT", root / "train_npz"),
             volume_root=resolve("VOLUME_ROOT", root / "test_vol_h5"),
             raw_root=resolve("SYNAPSE_RAW_ROOT", root / "Abdomen/RawData/TrainSet"),
             output_root=resolve("OUTPUT_ROOT", PROJECT_ROOT / "model_pth"),
             img_size=env("IMG_SIZE", 224 if dim == "2d" else 160, int),
             patch_depth=env("PATCH_DEPTH", 32, int), patches_per_case=env("PATCHES_PER_CASE", 16, int),
             batch_size=env("BATCH_SIZE", 2, int), epochs=env("MAX_EPOCHS", 1000, int),
             lr=env("BASE_LR", 1e-4, float), weight_decay=env("WEIGHT_DECAY", 1e-6, float),
             lr_decay_iters=env("LR_DECAY_ITERS", 250, int), feature_scale=env("FEATURE_SCALE", 4, int),
             num_workers=env("NUM_WORKERS", 4, int), optimizer=env("OPTIMIZER", "sgd").lower(),
             selection=env("SYNAPSE_SELECTION", "fixed"),
             topn_enabled=env("SYNAPSE_TOPK_ENABLED", 1, int), topn_size=env("SYNAPSE_TOPK_SIZE", 6, int),
             threshold=env("SYNAPSE_TOPK_DICE_THRESHOLD", 0, float), save_last=env("SAVE_LAST", 0, int),
             confirm_acdc_volume=env("CONFIRM_ACDC_VOLUME", 0, int),
             acdc_train_volume_root=resolve("ACDC_TRAIN_VOLUME_ROOT", ".") if os.environ.get("ACDC_TRAIN_VOLUME_ROOT") else None,
             acdc_valid_volume_root=resolve("ACDC_VALID_VOLUME_ROOT", ".") if os.environ.get("ACDC_VALID_VOLUME_ROOT") else None,
             valid_best_threshold=env("ACDC_BEST_DICE_THRESHOLD", 0, float),
             distance_unit="voxel_grid", metric_policy="emcad_legacy", run_purpose=env("RUN_PURPOSE", "unspecified"))
    if c["optimizer"] not in ("adam", "sgd") or c["selection"] not in ("fixed", "legacy"):
        raise ValueError("OPTIMIZER=adam|sgd; SYNAPSE_SELECTION=fixed|legacy")
    if any(c[k] not in (0,1) for k in ("save_last","topn_enabled","confirm_acdc_volume")):
        raise ValueError("Flags must be 0 or 1")
    if any(c[k] < 1 for k in ("batch_size","epochs","lr_decay_iters","patches_per_case","topn_size")) or c["num_workers"] < 0:
        raise ValueError("Invalid training counts")
    if any(c[k] < 32 or c[k] % 16 for k in ("img_size","patch_depth")) or not 1 <= c["feature_scale"] <= 64:
        raise ValueError("IMG_SIZE and PATCH_DEPTH >=32 and divisible by16; FEATURE_SCALE 1..64")
    if not all(math.isfinite(c[k]) for k in ("lr","weight_decay","threshold","valid_best_threshold")) or c["lr"] <= 0 or c["weight_decay"] < 0 or not 0 <= c["threshold"] <= 100 or not 0 <= c["valid_best_threshold"] <= 100:
        raise ValueError("Invalid LR/weight decay/threshold")
    if not 0 <= seed < 2**32:
        raise ValueError("Invalid seed")
    return c


def build(c):
    n = 9 if c["dataset"] == "synapse" else 4
    if c["model_dim"] == "2d":
        return SynapseAttentionUNet(c["feature_scale"], n_classes=n)
    # 直接调用作者原文件，不用二维类，不改内部卷积/AG/融合结构。
    return unet_CT_multi_att_dsv_3D(feature_scale=c["feature_scale"], n_classes=n,
                                  in_channels=1, is_deconv=False, nonlocal_mode="concatenation",
                                  attention_dsample=(2,2,2), is_batchnorm=True)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def complexity(net, c):
    from thop import profile
    model = copy.deepcopy(net).cpu().eval()
    shape = [1,1,c["img_size"],c["img_size"]]
    if c["model_dim"] == "3d":
        shape.insert(2,c["patch_depth"])
    with torch.inference_mode():
        macs, params = profile(model, inputs=(torch.zeros(shape),), verbose=False)
    return dict(input_shape=shape, thop_macs=float(macs), thop_params=int(params),
                **model_info(net), convention="raw MACs per input patch/slice; functional ops may be omitted")


def starts(depth, patch):
    """50% overlap；末块对齐尾部，保证每一层都被覆盖。"""
    if depth <= patch:
        return [0]
    out = list(range(0, depth-patch+1, patch//2))
    if out[-1] != depth-patch:
        out.append(depth-patch)
    return out


def predict(net, im, c, timing):
    """真实3D块预测，重叠区域在 logit 层平均；2D逐片。输出恢复原网格。"""
    device = next(net.parameters()).device
    size, depth, h, w = c["img_size"], *im.shape
    n = 9 if c["dataset"] == "synapse" else 4
    def forward(x):
        x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t = time.perf_counter()
        logits = net(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t
        timing["calls"] += 1
        if timing["calls"] > 5:
            timing["measured_calls"] += 1
            timing["forward_seconds"] += elapsed
        if logits.shape[:2] != (1,n) or tuple(logits.shape[2:]) != tuple(x.shape[2:]) or not torch.isfinite(logits).all():
            raise RuntimeError("Invalid model output")
        return logits[0].cpu().numpy()
    if c["model_dim"] == "2d":
        # 每片独立，不将深度当作 batch 以外的通道。
        p = np.stack([forward(resize_plane(plane,size,3)[None,None]).argmax(0) for plane in im])
    else:
        patch = c["patch_depth"]
        resized = resize_plane(im,size,3)
        padded = np.pad(resized, ((0,max(0,patch-depth)),(0,0),(0,0)))
        # 用滚动缓冲区而不是整病例的 N×D×H×W logits，降低主存压力。
        p = np.empty((len(padded),size,size),dtype=np.uint8)
        buf = np.zeros((n,patch,size,size),dtype=np.float32)
        counts = np.zeros(patch,dtype=np.int32)
        pos = 0
        for start in starts(len(padded),patch):
            shift = start-pos
            if shift:
                if not np.all(counts[:shift]):
                    raise RuntimeError("Uncovered slices")
                p[pos:start] = buf[:,:shift].argmax(0)
                buf[:,:patch-shift] = buf[:,shift:].copy()
                counts[:patch-shift] = counts[shift:].copy()
                buf[:,patch-shift:] = 0
                counts[patch-shift:] = 0
            buf += forward(padded[start:start+patch][None,None])
            counts += 1
            pos = start
        if not np.all(counts):
            raise RuntimeError("Uncovered final patch")
        p[pos:pos+patch] = buf.argmax(0)
        p = p[:depth]
    if (h,w) != (size,size):
        p = zoom(p, (1,h/size,w/size), order=0)
    if p.shape != im.shape:
        raise RuntimeError("Prediction was not restored to original grid")
    return p.astype(np.uint8)


def evaluate(net, protocol, split, full=False, output=None):
    c, classes = protocol.cfg, protocol.classes
    rows = []
    timing = dict(calls=0,measured_calls=0,forward_seconds=0.)
    t = time.perf_counter()
    report = Report(output,c["dataset"],["background",*classes]) if output and env("RESEARCH_DIAGNOSTICS",1,int) else None
    with readonly_evaluation(net):
        for case, im, gt in protocol.evaluation(split):
            pred = predict(net,im,c,timing)
            if report is not None:
                mats = case_matrices(pred,gt,len(classes)+1)
                metrics, extra = [], []
                for k in range(1,len(classes)+1):
                    v,e = pooled_author_metrics(pred==k,gt==k,counts_from_matrix(mats[0],k))
                    metrics.append(list(v))
                    extra.append(dict(dice=v[0],hd95=v[1],surface_diagnostics=e))
                report.add_case(case,pred,gt,extra,matrices=mats)
            else:
                metrics = [class_metrics(pred==k,gt==k,full) for k in range(1,len(classes)+1)]
            row = dict(case=case,per_class=metrics,mean_metrics=np.mean(metrics,axis=0).tolist())
            rows.append(row)
            if full:
                print("[CASE MEAN]",case,row["mean_metrics"],flush=True)
                for organ, values in zip(classes,metrics):
                    print("[CASE ORGAN]",case,organ,values,flush=True)
            if output:
                from utils.synapse_export import save_case
                save_case(output,case,im,gt,pred,save_png=bool(env("SAVE_PNG",1,int)),class_names=classes)
    if not rows:
        raise ValueError("Empty evaluation")
    means = np.mean([r["per_class"] for r in rows],axis=0)
    total = means.mean(axis=0)
    result = dict(mean_dice=float(total[0]),split=split,cases=len(rows),per_case=rows,
                  class_names=list(classes),per_class=means.tolist(),distance_unit=c["distance_unit"],
                  empty_policy=c["metric_policy"])
    if full:
        result.update(mean_hd95=float(total[1]),mean_iou=float(total[2]),mean_asd=float(total[3]))
        for organ, values in zip(classes,means):
            print("[ORGAN MEAN]",organ,values.tolist(),flush=True)
        print("[OVERALL] dice hd95 iou assd",total.tolist(),flush=True)
    if output:
        timing.update(forward_ms_per_call=1000*timing["forward_seconds"]/timing["measured_calls"] if timing["measured_calls"] else None,
                      warmup_calls_excluded=min(timing["calls"],5),evaluation_export_seconds=time.perf_counter()-t,
                      input_unit="3d_patch" if c["model_dim"]=="3d" else "2d_slice")
        result["timing"] = timing
        print("[TEST TIMING]",timing,flush=True)
        write_csv(output/"case_metrics.csv",[dict(case=r["case"],organ=organ,**dict(zip(("dice","hd95_grid","iou","assd_grid"),v))) for r in rows for organ,v in zip(classes,r["per_class"])])
        write_csv(output/"organ_metrics.csv",[dict(organ=organ,**dict(zip(("dice","hd95_grid","iou","assd_grid"),v))) for organ,v in zip(classes,means)])
        if report is not None:
            report.finish()
    return result


def new_dir(parent):
    parent.mkdir(parents=True,exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d%H%M%S")+"_",dir=parent))


def train(c, mode):
    print("[STARTUP_ARGS]",json.dumps(c,ensure_ascii=False,indent=2),flush=True)
    protocol = DataProtocol(c)
    print("[PREFLIGHT]",c["dataset"],c["model_variant"],"train cases",len(protocol.train_cases),
          "train items",len(protocol.train_names),"valid items",len(protocol.valid_names),"test items",len(protocol.test_names),flush=True)
    if mode == "preflight":
        print("[PREFLIGHT] paths and lists only, not GPU acceptance",flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    seed_all(c["seed"])
    net = build(c).cuda()
    emit("SKIPPED","pretrained_weights",None,reason="fresh_training_random_initialization")
    loader = DataLoader(protocol.training(),batch_size=c["batch_size"],shuffle=True,num_workers=c["num_workers"],pin_memory=True)
    if c["optimizer"] == "sgd":
        opt = torch.optim.SGD(net.parameters(),lr=c["lr"],weight_decay=c["weight_decay"],momentum=.9,nesterov=True)
    else:
        opt = torch.optim.Adam(net.parameters(),lr=c["lr"],weight_decay=c["weight_decay"],betas=(.9,.999))
    scheduler = torch.optim.lr_scheduler.StepLR(opt,step_size=c["lr_decay_iters"],gamma=.5)
    run = new_dir(Path(c["output_root"])/c["dataset"]/c["model_variant"]/f"seed_{c['seed']}")
    atomic_json(run/"config.json",c)
    atomic_json(run/"split_manifest.json",protocol.manifest())
    print("[RUN]",run,flush=True)
    if os.environ.get("ATTENTION_RUN_REF"):
        Path(os.environ["ATTENTION_RUN_REF"]).write_text(str(run)+"\n",encoding="utf-8")
    write_metadata(run/"run_metadata.json",dict(config=c,model=model_info(net),optimization=optimizer_info(opt,scheduler),
                   split_sha256=sha256_file(run/"split_manifest.json"),runtime=collect_runtime(PROJECT_ROOT,torch),
                   loss="author SoftDice all classes, smooth=.01",train_batches=len(loader)),"RUN_METADATA")
    print("[MODEL]",net,flush=True)
    if mode == "smoke":
        # 只运行两个真实训练 batch；不使用测试集选择，不产生正式 checkpoint。
        for i,(im,gt) in enumerate(loader):
            opt.zero_grad(set_to_none=True)
            loss = author_dice_loss(net(im.cuda()),gt.cuda())
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            loss.backward()
            if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for n,p in net.named_parameters() if "attentionblock" in n):
                raise RuntimeError("No finite nonzero attention gradient")
            opt.step()
            print("[SMOKE BATCH]",i,float(loss.detach()),flush=True)
            if i >= 1:
                break
        print("[SMOKE PASS] training batches only; no end-to-end acceptance",flush=True)
        return run
    write_metadata(run/"complexity.json",complexity(net,c),"COMPLEXITY")
    legacy = c["dataset"]=="synapse" and c["selection"]=="legacy"
    if legacy:
        print("[WARNING] test set used for ranking; NOT an independent test",flush=True)
    elif c["dataset"]=="synapse":
        print("[STRICT] fixed epoch; no test data inference or model selection during training; TopN ignored",flush=True)
    board = TopN(run,c["topn_enabled"],c["topn_size"],c["threshold"]) if legacy else None
    best, qualified = -1., False
    for epoch in range(1,c["epochs"]+1):
        start = time.perf_counter()
        net.train()
        loss_sum, samples = 0., 0
        for im,gt in loader:
            im,gt = im.cuda(non_blocking=True),gt.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = author_dice_loss(net(im),gt)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach())*len(im)
            samples += len(im)
        print(f"[TRAIN] epoch={epoch} loss={loss_sum/samples:.8f} lr={opt.param_groups[0]['lr']:.8g} samples={samples}",flush=True)
        opt.zero_grad(set_to_none=True)
        score = None
        full_result = None
        def full_once():
            nonlocal full_result
            if full_result is None:
                full_result = evaluate(net,protocol,"test",full=True)
            return full_result
        if legacy or c["dataset"]=="acdc":
            split = "test" if legacy else "valid"
            rank = evaluate(net,protocol,split)
            score = rank["mean_dice"]
            print("[RANK]",split,epoch,score,flush=True)
            TopN.append_csv(run/"epoch_organ_dice.csv",dict(epoch=epoch,mean_dice=score,**{k:v[0] for k,v in zip(protocol.classes,rank["per_class"])}))
            if legacy:
                board.observe(epoch,score,full_once,lambda path:save_weights(net,path))
            elif score>best:
                best = score
                # 阈值以下也必须保留验证最优；只保留一份，不访问 test。
                qualified = score*100>=c["valid_best_threshold"]
                save_weights(net,run/"best.pth")
                atomic_json(run/"best_validation.json",dict(epoch=epoch,dice=score,threshold_met=qualified))
                print("[BEST SAVED] validation",epoch,score,"threshold_met",qualified,flush=True)
        if epoch==c["epochs"]:
            if legacy and c["save_last"]:
                result=full_once()
                name=candidate_name(epoch,result["mean_dice"],result["mean_hd95"],result["per_class"],prefix="last_epoch")
                save_weights(net,run/name)
                atomic_json(run/"last_checkpoint.json",dict(checkpoint=name,metrics=result))
                print("[LAST SAVED]",name,flush=True)
            elif not legacy and (c["save_last"] or c["dataset"]=="synapse"):
                # 严格固定轮数模式必须保留最终模型，即使 SAVE_LAST=0（无其他模型选择）。
                save_weights(net,run/"last.pth")
                print("[LAST SAVED]",run/"last.pth",flush=True)
        elapsed=time.perf_counter()-start
        TopN.append_csv(run/"training_history.csv",dict(epoch=epoch,loss=loss_sum/samples,lr=opt.param_groups[0]["lr"],selection_dice=score,seconds=elapsed))
        print("[EPOCH END]",epoch,"seconds",round(elapsed,2),flush=True)
        scheduler.step()
    if c["dataset"]=="acdc" and not qualified:
        print("[BEST FALLBACK] no validation Dice reached threshold; best.pth retained",flush=True)
    print("[TRAIN COMPLETE]",run,flush=True)
    return run


def test(ckpt, expected_dataset, expected_dim):
    ckpt = Path(ckpt).expanduser().resolve(strict=True)
    c = read_json(ckpt.parent/"config.json","train_config")
    if c.get("dataset")!=expected_dataset or c.get("model_dim")!=expected_dim:
        raise ValueError("Checkpoint dataset/model dimension mismatch; old 2D checkpoints use start_test_synapse.sh")
    protocol = DataProtocol(c)
    if protocol.manifest()!=read_json(ckpt.parent/"split_manifest.json","split_manifest"):
        raise ValueError("Dataset split changed since training")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for test")
    if ckpt.suffix != ".pth":
        raise ValueError("Expected .pth checkpoint")
    net = build(c).cuda()
    load_weights(net,ckpt,torch,strict=True,kind="dual_attention_test_checkpoint",map_location="cpu",weights_only=True)
    output = new_dir(ckpt.parent/"test_results")
    if os.environ.get("ATTENTION_RUN_REF"):
        Path(os.environ["ATTENTION_RUN_REF"]).write_text(str(output)+"\n",encoding="utf-8")
    write_metadata(output/"test_config.json",dict(checkpoint=str(ckpt),checkpoint_sha256=sha256_file(ckpt),
                   config=c,model=model_info(net),runtime=collect_runtime(PROJECT_ROOT,torch)),"TEST_CONFIG")
    write_metadata(output/"complexity.json",complexity(net,c),"COMPLEXITY")
    result = evaluate(net,protocol,"test",full=True,output=output)
    atomic_json(output/"metrics.json",result)
    if expected_dataset=="synapse" and c["selection"]=="fixed" and ckpt.name=="last.pth":
        # 预先确定的最终权重不根据测试 Dice 替换或淘汰；仅另存指标文件名副本。
        name=candidate_name(c["epochs"],result["mean_dice"],result["mean_hd95"],result["per_class"],prefix="last_epoch")
        if not (ckpt.parent/name).exists():
            save_weights(net,ckpt.parent/name)
    print("[TEST RESULT]",output,result["mean_dice"],result["mean_hd95"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("preflight","smoke","train","test"))
    p.add_argument("dataset",choices=("synapse","acdc"))
    p.add_argument("model_dim",choices=("2d","3d"))
    p.add_argument("--seed",type=int,default=1234)
    p.add_argument("--checkpoint")
    a=p.parse_args()
    if a.phase=="test":
        if not a.checkpoint:
            p.error("--checkpoint required")
        test(a.checkpoint,a.dataset,a.model_dim)
    else:
        train(config(a.dataset,a.model_dim,a.seed),a.phase)


if __name__=="__main__":
    main()
