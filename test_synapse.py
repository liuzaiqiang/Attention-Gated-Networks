"""Synapse 独立只读测试；复用训练时完整评价函数，不改变训练或 TopN。"""
import argparse
import json
import tempfile
from datetime import datetime
from pathlib import Path
import torch
from models.synapse_attention_unet import SynapseAttentionUNet
from utils.synapse_data import read_list, CLASSES
from project_paths import PROJECT_ROOT
from utils.run_metadata import collect_runtime, model_info, sha256_file, write_metadata
from utils.file_load_audit import audit_load, read_json, load_weights
from utils.synapse_evaluation import evaluate_synapse
from research_diagnostics import Report,write_csv
from utils.synapse_complexity import complexity


def resolve_checkpoint(checkpoint, run_dir):
    if checkpoint:
        with audit_load("checkpoint_path_check", checkpoint) as info:
            ckpt = Path(checkpoint).expanduser().resolve(strict=True)
            info["resolved_path"] = str(ckpt)
            info["audit_status"] = "FOUND"
    else:
        run = Path(run_dir).expanduser().resolve(strict=True)
        manifest = read_json(run / "topn_manifest.json", "topn_manifest")
        # 队列只采用既定 Dice 排名第一名；不按照测试 HD95 重新挑选，不修改榜单。
        if manifest["enabled"] == 1:
            entries = manifest["entries"]
            if not entries:
                raise ValueError("No TopN checkpoint reached the configured threshold")
            name = entries[0]["checkpoint"]
        elif manifest["enabled"] == 0:
            name = "best.pth"
        else:
            raise ValueError("Invalid TopN manifest")
        if Path(name).name != name:
            raise ValueError("Invalid checkpoint filename in manifest")
        with audit_load("checkpoint_path_check", run / name) as info:
            ckpt = (run / name).resolve(strict=True)
            info["resolved_path"] = str(ckpt)
            info["audit_status"] = "FOUND"
        if ckpt.parent != run:
            raise ValueError("Checkpoint must belong to this run")
    if not ckpt.is_file() or ckpt.suffix != ".pth":
        raise ValueError("Expected a .pth checkpoint")
    return ckpt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", help="explicit trusted checkpoint, for manual testing")
    source.add_argument("--run-dir", help="exact completed training directory, for the seed queue")
    p.add_argument("--train-config", default=None)
    p.add_argument("--volume-root", default=None)
    p.add_argument("--list-dir", default=None)
    p.add_argument("--expected-seed", type=int, default=None)
    p.add_argument("--save-png",type=int,choices=(0,1),default=1)
    p.add_argument("--research-diagnostics",type=int,choices=(0,1),default=1)
    args = p.parse_args()
    print('[STARTUP_ARGS]', json.dumps(vars(args), ensure_ascii=False, indent=2), flush=True)
    ckpt = resolve_checkpoint(args.checkpoint, args.run_dir)
    config_path = Path(args.train_config).expanduser().resolve(strict=True) if args.train_config else ckpt.parent / "config.json"
    config = read_json(config_path, "train_config")
    if config.get("model_variant") != "2d_engineering_adaptation" or config.get("protocol") != "18_train_12_selection":
        raise ValueError("Not a compatible Synapse training configuration")
    if args.expected_seed is not None and config["seed"] != args.expected_seed:
        raise ValueError("Checkpoint seed does not match queue seed")
    size = int(config["img_size"])
    scale = int(config["feature_scale"])
    list_dir = Path(args.list_dir or config["list_dir"]).expanduser().resolve(strict=True)
    vol_root = Path(args.volume_root or config["volume_root"]).expanduser().resolve(strict=True)
    names = read_list(list_dir / "test_vol.txt", r"case\d+")
    split = read_json(ckpt.parent / "split_manifest.json", "split_manifest")
    if len(names) != 12 or names != split["test_vol"]:
        raise ValueError("Evaluation list differs from training split manifest")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for standalone testing")
    net = SynapseAttentionUNet(scale).cuda()
    # 只加载本项目自己生成的可信 state_dict；严格匹配全部网络键。
    load_weights(net, ckpt, torch, strict=True, kind="synapse_test_checkpoint", map_location="cpu", weights_only=True)
    net.eval()
    output_base=ckpt.parent / "test_results"
    output_base.mkdir(parents=True,exist_ok=True)
    output=Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d%H%M%S")+"_",dir=output_base))
    # 独立测试在实际推理之前持久化所选权重、训练配置快照和评价环境，失败也有追溯依据。
    write_metadata(output / "test_config.json", {
        "stage":"test", "cli_args":vars(args), "checkpoint":str(ckpt),
        "checkpoint_sha256":sha256_file(ckpt), "checkpoint_bytes":ckpt.stat().st_size,
        "train_config_path":str(config_path), "train_config_sha256":sha256_file(config_path),
        "train_config_snapshot":config, "list_dir":str(list_dir), "volume_root":str(vol_root),
        "test_list_sha256":sha256_file(list_dir/"test_vol.txt"), "test_cases":names,
        "seed":config["seed"], "image_size":size, "feature_scale":scale,
        "class_names":["background",*CLASSES], "metric_policy":"emcad_legacy",
        "distance_unit":"voxel", "selection_protocol":"same_12_cases_not_independent_test",
        "model":model_info(net), "runtime":collect_runtime(PROJECT_ROOT,torch)
    },"TEST_CONFIG")
    write_metadata(output/"complexity.json",complexity(net,size),"COMPLEXITY")
    report=Report(output,"Synapse",["background",*CLASSES]) if args.research_diagnostics else None
    result = evaluate_synapse(net, vol_root, names, size, full=True,output=output,save_png=bool(args.save_png),research_report=report)
    if report is not None:
        report.finish()
    rows=[dict(case=row["case"],class_id=i,organ=organ,**dict(zip(("dice","hd95_grid","iou","assd_grid"),values))) for row in result["per_case"] for i,(organ,values) in enumerate(zip(CLASSES,row["per_class"]),1)]
    write_csv(output/"case_metrics.csv",rows)
    write_csv(output/"organ_metrics.csv",[dict(organ=organ,**dict(zip(("dice","hd95_grid","iou","assd_grid"),values))) for organ,values in zip(CLASSES,result["per_class"])])
    result.update(checkpoint=str(ckpt), train_config=str(config_path), seed=config["seed"],
                  selection_protocol="same_12_cases_not_independent_test")
    (output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("[TEST RESULT]", output, "dice=", result["mean_dice"], "hd95=", result["mean_hd95"], flush=True)


if __name__ == "__main__":
    main()
