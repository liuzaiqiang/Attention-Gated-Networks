"""Synapse 专用入口。原生3D和其他任何数据集均不引用本文件或 TopN。"""
import argparse
import json
import random
import time
import tempfile
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from project_paths import PROJECT_ROOT,DEFAULT_DATA_DIR
from models.synapse_attention_unet import SynapseAttentionUNet,author_dice_loss
from utils.synapse_data import verify_split,SynapseTrain,CLASSES
from utils.run_metadata import collect_runtime, model_info, optimizer_info, sha256_file, write_metadata
from utils.synapse_evaluation import evaluate_synapse,save_weights
from utils.topn_selection import TopN,validate_topn,candidate_name
from utils.synapse_complexity import complexity
from utils.file_load_audit import emit


def parser():
    import os
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",default=str(Path(os.environ.get("DATA_ROOT",str(DEFAULT_DATA_DIR)))/"Synapse"))
    p.add_argument("--list-dir",default=None)
    p.add_argument("--train-root",default=None)
    p.add_argument("--volume-root",default=None)
    p.add_argument("--output-root",default=str(PROJECT_ROOT/"model_pth"))
    p.add_argument("--img-size",type=int,default=224)
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--epochs",type=int,default=1000)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--weight-decay",type=float,default=1e-6)
    p.add_argument("--lr-decay-iters",type=int,default=250)
    p.add_argument("--feature-scale",type=int,default=4)
    p.add_argument("--num-workers",type=int,default=4)
    p.add_argument("--seed",type=int,default=1234)
    p.add_argument("--synapse-topk-enabled",type=int,choices=(0,1),default=1)
    p.add_argument("--synapse-topk-size",type=int,default=6)
    p.add_argument("--synapse-topk-dice-threshold",type=float,default=0.)
    p.add_argument("--save-last",type=int,choices=(0,1),default=0)
    p.add_argument("--mode",choices=("preflight","train"),default="preflight")
    return p


def train(args):
    print('[STARTUP_ARGS]', json.dumps(vars(args), ensure_ascii=False, indent=2), flush=True)
    validate_topn(args.synapse_topk_enabled,args.synapse_topk_size,args.synapse_topk_dice_threshold)
    if not 0<=args.synapse_topk_dice_threshold<=100 or args.synapse_topk_size<1:
        raise ValueError("Invalid TopN settings")
    if args.img_size<32 or args.img_size%16 or min(args.batch_size,args.epochs,args.lr_decay_iters)<1 or args.num_workers<0:
        raise ValueError("Invalid hyperparameters")
    if not np.isfinite([args.lr,args.weight_decay]).all() or args.lr<=0 or args.weight_decay<0:
        raise ValueError("Invalid LR/weight decay")
    root=Path(args.data_root).expanduser().resolve()
    lists=Path(args.list_dir or root/"lists/lists_Synapse").expanduser().resolve()
    train_names,test_names,train_root,vol_root=verify_split(root,lists,args.volume_root,args.train_root)
    args.data_root,args.list_dir,args.train_root,args.volume_root=map(str,(root,lists,train_root.resolve(),vol_root.resolve()))
    print("[PREFLIGHT] train_cases=18 evaluation_cases=12 train_slices=",len(train_names),flush=True)
    if args.mode=="preflight":
        print("[PREFLIGHT] filenames only; no training or real tensor/GPU acceptance",flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for formal training")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    net=SynapseAttentionUNet(args.feature_scale).cuda()
    emit('SKIPPED','pretrained_weights',None,reason='fresh_training_random_initialization')
    data=SynapseTrain(train_root,train_names,args.img_size)
    loader=DataLoader(data,batch_size=args.batch_size,shuffle=True,num_workers=args.num_workers,pin_memory=True)
    # 原作者默认 SGD、momentum .9、Nesterov、StepLR(250,.5)、SoftDice；不依照 EMCAD 更改优化器。
    opt=torch.optim.SGD(net.parameters(),lr=args.lr,momentum=.9,nesterov=True,weight_decay=args.weight_decay)
    scheduler=torch.optim.lr_scheduler.StepLR(opt,step_size=args.lr_decay_iters,gamma=.5)
    base=Path(args.output_root).expanduser().resolve().joinpath("Synapse","attention_unet_2d_multi_att_dsv",
        f"img_{args.img_size}",f"batch_{args.batch_size}",f"epochs_{args.epochs}",f"lr_{args.lr}",
        f"feature_scale_{args.feature_scale}",f"wd_{args.weight_decay}",f"step_{args.lr_decay_iters}",
        f"seed_{args.seed}",f"topn_{args.synapse_topk_size if args.synapse_topk_enabled else 'off'}",
        f"threshold_{args.synapse_topk_dice_threshold}")
    base.mkdir(parents=True,exist_ok=True)
    run=Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d%H%M%S")+"_",dir=base))
    config={**vars(args),"model_variant":"2d_engineering_adaptation","protocol":"18_train_12_selection",
            "loss":"author_softdice","metric_policy":"emcad_legacy","distance_unit":"voxel"}
    (run/"config.json").write_text(json.dumps(config,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    (run/"split_manifest.json").write_text(json.dumps({"train":train_names,"test_vol":test_names},indent=2)+"\n",encoding="utf-8")
    # 原 config.json 与 split_manifest.json 保持既有结构；补充实际生效的固定参数和运行环境。
    write_metadata(run/"run_metadata.json", {
        "stage":"train", "run_dir":str(run), "effective_config":config,
        "config_sha256":sha256_file(run/"config.json"),
        "split_manifest_sha256":sha256_file(run/"split_manifest.json"),
        "list_sha256":{name:sha256_file(lists/name) for name in ("train.txt","test_vol.txt")},
        "dataset":{"train_cases":18,"evaluation_cases":12,"train_slices":len(train_names),
                   "train_batches":len(loader),"class_names":["background",*CLASSES],
                   "augmentation":"synchronized rot90/flip or rotation [-20,19]; image resize cubic; label nearest",
                   "image_dtype":"float32","label_dtype":"int64","evaluation":"slice inference; volume metrics"},
        "model":{**model_info(net),"input_channels":1,"output_classes":9,
                 "feature_channels":[v//args.feature_scale for v in (64,128,256,512,1024)],
                 "attention_mode":"concatenation","attention_subsample":[2,2],
                 "attention_gates":6,"initialization":"author_kaiming_random","pretrained_weights":None,
                 "output":"four scale logits fused into one prediction"},
        "optimization":optimizer_info(opt,scheduler),
        "loss_details":{"name":"author_softdice","smooth":0.01,"includes_background":True},
        "dataloader":{"batch_size":loader.batch_size,"num_workers":loader.num_workers,
                      "pin_memory":loader.pin_memory,"drop_last":loader.drop_last,
                      "sampler":type(loader.sampler).__name__},
        "runtime":collect_runtime(PROJECT_ROOT,torch),
        "evaluation_role":"12 cases used for checkpoint selection; not independent test"
    },"RUN_METADATA")
    board=TopN(run,args.synapse_topk_enabled,args.synapse_topk_size,args.synapse_topk_dice_threshold)
    print("[RUN]",run,flush=True)
    print("[MODEL]", net, flush=True)
    print("[PARAMETERS]", model_info(net), flush=True)
    write_metadata(run/"complexity.json",complexity(net,args.img_size),"COMPLEXITY")
    for epoch in range(1,args.epochs+1):
        epoch_start=time.perf_counter()
        net.train()
        total_loss=0.0
        samples=0
        for step,(images,labels) in enumerate(loader,1):
            images,labels=images.cuda(non_blocking=True),labels.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss=author_dice_loss(net(images),labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            opt.step()
            total_loss += loss.detach().item()*images.shape[0]
            samples += images.shape[0]
        train_seconds=time.perf_counter()-epoch_start
        print(f"[TRAIN] epoch={epoch} samples={samples} loss={total_loss/samples:.8f} lr={opt.param_groups[0]['lr']} seconds={train_seconds:.2f}",flush=True)
        # 清除训练残留梯度。评估只有 net 和读取路径，没有 optimizer、scheduler 或训练 loader。
        opt.zero_grad(set_to_none=True)
        rank_result=evaluate_synapse(net,vol_root,test_names,args.img_size)
        rank=rank_result["mean_dice"]
        print("[SYNAPSE RANK]",epoch,rank,flush=True)
        TopN.append_csv(run/"epoch_organ_dice.csv",dict(epoch=epoch,mean_dice=rank,**{name:v[0] for name,v in zip(CLASSES,rank_result["per_class"])}))
        full_result=None
        def full_once():
            nonlocal full_result
            if full_result is None:
                full_result=evaluate_synapse(net,vol_root,test_names,args.img_size,full=True)
            return full_result
        board.observe(epoch,rank,full_once,lambda path:save_weights(net,path))
        if epoch==args.epochs and args.save_last:
            result=full_once()
            name=candidate_name(epoch,result["mean_dice"],result["mean_hd95"],result["per_class"],prefix="last_epoch")
            save_weights(net,run/name)
            (run/"last_checkpoint.json").write_text(json.dumps(dict(checkpoint=name,metrics=result),ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
            print("[LAST SAVED]",name,flush=True)
        elapsed=time.perf_counter()-epoch_start
        TopN.append_csv(run/"training_history.csv",dict(epoch=epoch,loss=total_loss/samples,lr=opt.param_groups[0]["lr"],train_seconds=train_seconds,epoch_seconds=elapsed,selection_dice=rank))
        print(f"[EPOCH END] epoch={epoch} seconds={elapsed:.2f}",flush=True)
        # 学习率只由固定 epoch 调度，不读取 12 例指标。
        scheduler.step()


if __name__=="__main__":
    train(parser().parse_args())
