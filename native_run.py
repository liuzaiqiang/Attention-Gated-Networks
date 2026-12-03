"""原生 3D CT 配置预检和独立运行目录预留；不会启动训练。"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
from project_paths import PROJECT_ROOT, resolve_data_path, resolve_pretrained_path
from utils.topn_selection import validate_topn


def safe(value):
    """用于目录名，不用于改变真实配置值。"""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip(".-_") or "na"


def verify_native_layout(root):
    """验证原作者 NIfTI 文件布局；文件名不等于患者标识。"""
    seen = set()
    counts = {}
    for split in ("train", "validation", "test"):
        names = []
        for kind in ("image", "label"):
            directory = root / split / kind
            if not directory.is_dir():
                raise FileNotFoundError(str(directory))
            found = {p.name for p in directory.glob("*.nii.gz") if p.is_file()}
            if not found:
                raise ValueError("No .nii.gz files: " + str(directory))
            if any((directory / name).stat().st_size == 0 for name in found):
                raise ValueError("Empty NIfTI file: " + str(directory))
            names.append(found)
        if names[0] != names[1]:
            raise ValueError("Image/label basenames differ in " + split + "; verify pairing before training")
        if seen.intersection(names[0]):
            raise ValueError("Repeated filenames across splits: " + split)
        seen.update(names[0])
        counts[split] = len(names[0])
    return counts


def topn_settings(training):
    enabled = int(os.environ.get("TOPN_ENABLED", training.get("topn_enabled", 1)))
    size = int(os.environ.get("TOPN_SIZE", training.get("topn_size", 6)))
    threshold = float(os.environ.get("TOPN_DICE_THRESHOLD", training.get("topn_dice_threshold", 0.0)))
    # 配置归档必须为有限数值，即使开关关闭也不能将 NaN 写进 JSON。
    validate_topn(enabled, size, threshold)
    if not 0 <= threshold <= 100 or size < 1:
        raise ValueError("Invalid TopN size or threshold")
    return {"topn_enabled": enabled, "topn_size": size, "topn_dice_threshold": threshold}


def prepare(config_path, output_root):
    """预留原生配置的独立实验目录，保存可追溯的原始配置及有效路径。"""
    raw = Path(config_path).read_bytes()
    config = json.loads(raw)
    model, training = config["model"], config["training"]
    if model["type"] != "seg" or model["tensor_dim"] != "3D" or training["arch_type"] != "acdc_sax":
        raise ValueError("This preflight supports only the author's native 3D segmentation configuration")
    if not model["isTrain"] or model["continue_train"]:
        raise ValueError("This preflight reserves a fresh training run, not inference or resume")
    training.update(topn_settings(training))
    root = resolve_data_path(config["data_path"][training["arch_type"]])
    counts = verify_native_layout(root)
    config["data_path"][training["arch_type"]] = str(root)
    if model.get("path_pre_trained_model"):
        model["path_pre_trained_model"] = str(resolve_pretrained_path(model["path_pre_trained_model"]))
    size = "x".join(map(str, config["augmentation"][training["arch_type"]]["patch_size"]))
    parts = ("native_3d", "dataset_" + safe(root.name), "model_" + safe(model["model_type"]),
             "img_" + safe(size), "batch_" + safe(training["batchSize"]),
             "epochs_" + safe(training["n_epochs"]), "lr_" + safe(model["lr_rate"]),
             "feature_scale_" + safe(model["feature_scale"]), "loss_" + safe(model["criterion"]),
             "classes_" + safe(model.get("output_nc", "na")), "wd_" + safe(model.get("l2_reg_weight", "na")),
             "topn_" + safe(training["topn_size"] if training["topn_enabled"] else "off"),
             "topn_threshold_" + safe(training["topn_dice_threshold"]))
    base = Path(output_root).expanduser().resolve().joinpath(*parts)
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    for index in range(10000):
        run = base / (stamp if index == 0 else f"{stamp}_{index:02d}")
        try:
            run.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError("Could not reserve unique run directory")
    model["checkpoints_dir"] = str(run.parent)
    model["experiment_name"] = run.name
    (run / "original_config.json").write_bytes(raw)
    effective = (json.dumps(config, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    (run / "config.json").write_bytes(effective)
    preflight = {"state": "LAYOUT_ONLY_NOT_TRAINING_APPROVAL", "counts": counts,
                 "original_config_sha256": hashlib.sha256(raw).hexdigest(),
                 "effective_config_sha256": hashlib.sha256(effective).hexdigest(),
                 "patient_level_overlap_verified": False, "tensor_contents_verified": False}
    (run / "preflight.json").write_text(json.dumps(preflight, indent=2) + "\n", encoding="utf-8")
    return run


def claim_training_config(config_path, output_root=None):
    """新实验使用参数分层目录，已预留配置只允许首次启动，防止覆盖历史权重。"""
    source = Path(config_path).expanduser().resolve()
    config = json.loads(source.read_text(encoding="utf-8"))
    model, training = config["model"], config["training"]
    # 旧的恢复训练、其他模型或诊断入口不擅自重定向；本函数只管理原生新建分割实验。
    if not model["isTrain"] or model["continue_train"]:
        raise ValueError("TopN native training requires fresh training config; resume is not supported")
    if model["type"] != "seg" or model["tensor_dim"] != "3D" or training["arch_type"] != "acdc_sax":
        raise ValueError("Only native 3D segmentation is implemented; Synapse is not implemented")
    if source.name == "config.json" and (source.parent / "preflight.json").is_file():
        run = source.parent
        expected = (Path(model["checkpoints_dir"]) / model["experiment_name"]).resolve()
        if expected != run:
            raise ValueError("Prepared configuration directory does not match checkpoint directory")
        settings = topn_settings(training)
        if any(training.get(k) != v for k,v in settings.items()):
            raise ValueError("TopN settings differ from prepared config; prepare a new run")
        preflight = json.loads((run / "preflight.json").read_text(encoding="utf-8"))
        if preflight.get("effective_config_sha256") != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError("Prepared config changed or predates integrity check; prepare a new run from original_config.json")
    else:
        run = prepare(source, output_root or os.environ.get("OUTPUT_ROOT", str(PROJECT_ROOT / "model_pth")))
    # 不允许一个准备好的目录重复进入训练。即使进程异常退出，也必须显式处理旧记录。
    if any(run.glob("*.pth")):
        raise FileExistsError("Checkpoint already exists in " + str(run))
    with (run / "training.started").open("x", encoding="utf-8") as marker:
        marker.write(str(os.getpid()) + "\n")
    return run / "config.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/config_unet_ct_multi_att_dsv.json"))
    parser.add_argument("--output-root", default=str(PROJECT_ROOT / "model_pth"))
    args = parser.parse_args()
    print(prepare(args.config, args.output_root))
