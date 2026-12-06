"""仅 Synapse 专用动态 TopN：12病例 Dice 排名；不依赖 PyTorch。"""
import csv
import json
import math
import os
from decimal import Decimal
from pathlib import Path


def validate_topn(enabled, size, threshold):
    if type(enabled) is not int or enabled not in (0, 1):
        raise ValueError("TOPN_ENABLED must be 0 or 1")
    if enabled and (type(size) is not int or size < 1):
        raise ValueError("TOPN_SIZE must be a positive integer")
    if enabled and (not math.isfinite(threshold) or not 0 <= threshold <= 100):
        raise ValueError("TOPN_DICE_THRESHOLD must be a percentage in [0,100]")


def should_enter(score, board, size, threshold):
    validate_topn(1, size, threshold)
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid validation Dice")
    if Decimal(str(score)) * 100 < Decimal(str(threshold)):
        return False
    return len(board) < size or score > min(row["rank_dice"] for row in board)


def candidate_name(epoch, dice, hd95, per_class, prefix='epoch'):
    if epoch < 1 or not math.isfinite(dice) or not 0 <= dice <= 1 or not math.isfinite(hd95) or hd95 < 0:
        raise ValueError("Invalid checkpoint metrics")
    # 各器官来自同一次完整病例评价，顺序固定为标签 1..8。
    organs = ("Aorta", "GB", "KL", "KR", "Liver", "PC", "SP", "SM")
    values = [float(row[0]) for row in per_class]
    if len(values) != 8 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError("Expected eight finite organ Dice fractions")
    suffix = "_".join(f"{organ}{value * 100:.2f}" for organ, value in zip(organs, values))
    return f"{prefix}_{epoch:03d}_dice_{dice * 100:.2f}_hd95_{hd95:.2f}_{suffix}.pth"


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class TopN:
    """独立新实验榜单；候选全测成功且权重写入后才更新榜单，淘汰只作用于本榜单。"""
    def __init__(self, root, enabled, size, threshold):
        validate_topn(enabled, size, threshold)
        self.root = Path(root)
        self.enabled, self.size, self.threshold = enabled, size, threshold
        self.board, self.best = [], -math.inf
        self.manifest = self.root / "topn_manifest.json"
        self.history = self.root / "topn_history.jsonl"
        self.csv = self.root / "topn_history.csv"
        self.validation = self.root / "validation_metrics.csv"
        if any(p.exists() for p in (self.manifest, self.history, self.csv, self.validation)):
            raise FileExistsError("TopN requires a new run; resume is not implemented")
        self.publish()

    def publish(self):
        atomic_json(self.manifest, {"enabled": self.enabled, "topn_size": self.size,
            "dice_threshold_percent": self.threshold, "ranking_metric": "test_vol_selection_dice_fraction",
            "filename_metrics_split": "test_vol", "entries": self.board,
            "best_validation_dice": self.best if math.isfinite(self.best) else None})

    @staticmethod
    def append_csv(path, row):
        with path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)

    def observe(self, epoch, score, full_evaluate, save_weights):
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid validation Dice")
        self.append_csv(self.validation, {"epoch": epoch, "mean_dice": score})
        if not self.enabled:
            if score > self.best:
                save_weights(self.root / "best.pth")
                self.best = score
                self.publish()
            return False
        if not should_enter(score, self.board, self.size, self.threshold):
            return False
        metrics = full_evaluate()
        name = candidate_name(epoch, metrics["mean_dice"], metrics["mean_hd95"], metrics["per_class"])
        row = {"epoch": epoch, "rank_dice": score, "checkpoint": name, **metrics}
        # 先校验所有指标 JSON 可序列化；不能将 NaN 或 Inf 写入榜单。
        serialized = json.dumps(row, ensure_ascii=False, allow_nan=False)
        path = self.root / name
        if path.exists():
            raise FileExistsError(path)
        save_weights(path)
        ranked = sorted([*self.board, row], key=lambda x: (-x["rank_dice"], x["epoch"]))
        self.board, removed = ranked[:self.size], ranked[self.size:]
        with self.history.open("a", encoding="utf-8") as f:
            f.write(serialized + "\n")
        self.append_csv(self.csv, {"epoch": epoch, "rank_dice": score,
            "mean_dice": metrics["mean_dice"], "mean_hd95": metrics["mean_hd95"],
            "mean_iou": metrics["mean_iou"], "mean_asd": metrics["mean_asd"],
            "checkpoint": name, "per_case": json.dumps(metrics["per_case"], ensure_ascii=False)})
        self.publish()
        for old in removed:
            old_name = old["checkpoint"]
            if Path(old_name).name != old_name or not old_name.startswith("epoch_"):
                raise ValueError("Unsafe displaced checkpoint path")
            (self.root / old_name).unlink()
            print("[TOPN EVICTED]", old_name, flush=True)
        print("[TOPN SAVED]", name, "rank_dice=", score, flush=True)
        return True
