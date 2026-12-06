"""有限步验收：不启动正式训练，不用12例进行权重筛选，输出独立 SMOKE_TEST 目录。"""
import argparse
import json
import tempfile
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from models.synapse_attention_unet import SynapseAttentionUNet,author_dice_loss
from utils.synapse_data import verify_split,SynapseTrain,load_volume
from utils.synapse_evaluation import save_weights,class_metrics
from utils.readonly_evaluation import readonly_evaluation
from utils.synapse_export import save_case
from utils.synapse_complexity import complexity
from utils.file_load_audit import load_weights
from train_synapse import parser

def main():
    p=parser()
    p.add_argument("--smoke-device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--max-train-batches",type=int,default=2)
    args=p.parse_args()
    if args.max_train_batches<1 or args.batch_size<1:
        raise ValueError("positive batch counts required")
    device=torch.device(args.smoke_device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    root=Path(args.data_root).expanduser().resolve()
    lists=Path(args.list_dir or root/"lists/lists_Synapse")
    train,names,train_root,volume_root=verify_split(root,lists,args.volume_root,args.train_root)
    base=Path(args.output_root)/"SMOKE_TEST"
    base.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix="smoke_",dir=base))
    print("[SMOKE OUTPUT]",out,flush=True)
    torch.manual_seed(args.seed)
    net=SynapseAttentionUNet(args.feature_scale).to(device)
    opt=torch.optim.SGD(net.parameters(),lr=args.lr,momentum=.9,nesterov=True,weight_decay=args.weight_decay)
    scheduler=torch.optim.lr_scheduler.StepLR(opt,step_size=args.lr_decay_iters,gamma=.5)
    stats=complexity(net,args.img_size)
    def step(x,y):
        net.train()
        opt.zero_grad(set_to_none=True)
        before=net.final.weight.detach().clone()
        logits=net(x)
        assert tuple(logits.shape)==(x.shape[0],9,args.img_size,args.img_size)
        loss=author_dice_loss(logits,y)
        assert torch.isfinite(logits).all() and torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        assert any(p.grad is not None and p.grad.abs().sum().item()>0 for n,p in net.named_parameters() if "attentionblock" in n)
        opt.step()
        assert not torch.equal(before,net.final.weight)
        return float(loss.detach().item())
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
    start=time.perf_counter()
    x=torch.randn(args.batch_size,1,args.img_size,args.img_size,device=device)
    y=torch.randint(0,9,(args.batch_size,args.img_size,args.img_size),device=device)
    stats["synthetic_loss"]=step(x,y)
    loader=DataLoader(SynapseTrain(train_root,train,args.img_size),batch_size=args.batch_size,num_workers=args.num_workers,shuffle=False)
    losses=[]
    for i,(a,b) in enumerate(loader):
        if i>=args.max_train_batches: break
        losses.append(step(a.to(device),b.to(device)))
    assert losses
    scheduler.step()
    ckpt=out/"smoke.pth"
    save_weights(net,ckpt)
    restored=SynapseAttentionUNet(args.feature_scale).to(device)
    load_weights(restored,ckpt,torch,strict=True,kind="smoke_checkpoint",map_location="cpu",weights_only=True)
    with readonly_evaluation(net),readonly_evaluation(restored):
        torch.testing.assert_close(net(x),restored(x),rtol=1e-5,atol=1e-6)
    # 只检查首个固定评价病例的文件、shape、首张图接口。不是完整测试指标，不作模型选择。
    image,gt=load_volume(volume_root,names[0])
    from scipy.ndimage import zoom
    h,w=image[0].shape
    plane=zoom(image[0],(args.img_size/h,args.img_size/w),order=3)
    with readonly_evaluation(restored):
        pred=restored(torch.as_tensor(plane,dtype=torch.float32,device=device)[None,None]).argmax(1)[0].cpu().numpy()
    pred=zoom(pred,(h/args.img_size,w/args.img_size),order=0).astype("uint8")
    save_case(out,"interface_only",image[:1],gt[:1],pred[None],save_png=True)
    stats.update(real_losses=losses,real_batches=len(losses),elapsed_seconds=time.perf_counter()-start,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
                 checkpoint_reload="PASS",case_file_and_slice_export="PASS",full_test="NOT RUN",formal_acceptance="NOT RUN")
    (out/"smoke_report.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("[SMOKE RESULT]",stats,flush=True)

if __name__=="__main__":
    main()
