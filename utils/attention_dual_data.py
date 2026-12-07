"""双维度数据接口。公共数据只读；任何病例重建必须依据已存在的名单。"""
import re
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import zoom, rotate
from torch.utils.data import Dataset
from utils.file_load_audit import audit_load, new_load_flag
from utils.synapse_data import read_list, verify_split, load_volume, check_pair, SynapseTrain, CLASSES

ACDC_CLASSES = ("RV", "MYO", "LV")
SLICE = re.compile(r"^(case_?\d+)_slice(ED|ES)_(\d+)(?:\.npz)?$", re.I)
VOLUME = re.compile(r"^(case_?\d+)_volume_(ED|ES)(?:\.npz)?$", re.I)


def patient(name):
    match = re.match(r"^case_?(\d+)_", name, re.I)
    if not match:
        raise ValueError("Cannot determine ACDC patient: " + name)
    return int(match.group(1))


def acdc_list(root, lists, split):
    """沿用 EMCAD 名单和目录；不随机拆分，不容许跨目录文件名。"""
    names = (lists / (split + ".txt")).read_text(encoding="utf-8").splitlines()
    names = [n.strip() for n in names if n.strip()]
    pattern = VOLUME if split == "test" else SLICE
    if not names or any(not pattern.fullmatch(n) for n in names):
        raise ValueError("Invalid ACDC " + split + " list; expected case/phase/index names")
    names = [n if n.lower().endswith(".npz") else n + ".npz" for n in names]
    keys = [(patient(n), *[x.lower() for x in pattern.fullmatch(n).groups()[1:]]) for n in names]
    # 整数切片编号也须唯一，防止 1 和 001 指向同一层。
    keys = [(*k[:2], int(k[2])) if len(k) == 3 else k for k in keys]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate ACDC samples in " + split)
    for name in names:
        path = root / split / name
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    return names


def acdc_groups(names):
    groups = defaultdict(list)
    for name in names:
        m = SLICE.fullmatch(name)
        if not m:
            raise ValueError("Invalid ACDC slice " + name)
        case = f"case_{patient(name):03d}_volume_{m[2].upper()}"
        groups[case].append((int(m[3]), name))
    result = {}
    for case, items in sorted(groups.items()):
        items.sort()
        indices = [i for i, _ in items]
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError("Non-contiguous ACDC slices: " + case)
        result[case] = [name for _, name in items]
    return result


def read_acdc(path, ndim, flag=None):
    with audit_load("acdc_npz", path, flag=flag):
        with np.load(path, allow_pickle=False) as f:
            im, gt = f["img"], f["label"]
        if im.ndim != ndim or im.shape != gt.shape or not im.size:
            raise ValueError("Invalid ACDC image/label shape: " + str(path))
        if not np.isfinite(im).all() or not np.isfinite(gt).all() or not np.equal(gt, np.floor(gt)).all():
            raise ValueError("Invalid ACDC values: " + str(path))
        if gt.min() < 0 or gt.max() > 3:
            raise ValueError("ACDC labels must be 0..3: " + str(path))
    return im.astype(np.float32), gt.astype(np.int64)


def stack_acdc(root, split, names, flag=None):
    pairs = [read_acdc(root / split / n, 2, flag=flag) for n in names]
    return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])


def raw_paths(raw, case):
    number = case.removeprefix("case")
    def find(folder, stem):
        candidates = [raw / folder / (stem + ext) for ext in (".nii.gz", ".nii")]
        hits = [p for p in candidates if p.is_file() and p.stat().st_size]
        if len(hits) != 1:
            raise FileNotFoundError("Expected exactly one raw NIfTI: " + str(candidates))
        return hits[0]
    return find("img", "img" + number), find("label", "label" + number)


def read_raw_synapse(raw, case):
    """真实体数据，采用 EMCAD 参考窗宽；不把单切片复制成伪3D。"""
    import nibabel as nib
    ip, lp = raw_paths(raw, case)
    with audit_load("synapse_raw_nifti", ip):
        i, l = nib.load(str(ip)), nib.load(str(lp))
        if i.shape != l.shape or not np.allclose(i.affine, l.affine, atol=1e-4):
            raise ValueError("NIfTI image/label spatial mismatch: " + case)
        im = i.get_fdata(dtype=np.float32).transpose(2, 0, 1)
        gt = l.get_fdata(dtype=np.float32).transpose(2, 0, 1)
        check_pair(im, gt, 3)
        im = (np.clip(im, -125, 275) + 125) / 400
    return im, gt.astype(np.int64)


def resize_plane(im, size, order):
    if im.shape[-2:] == (size, size):
        return im
    factors = (size / im.shape[-2], size / im.shape[-1])
    if im.ndim == 3:
        factors = (1, *factors)
    return zoom(im, factors, order=order)


def paired_transform(im, gt, size, augment=True):
    """同一几何变换同时作用于整卷的所有切片；不混合 ED/ES。"""
    if augment:
        choice = random.random()
        if choice > .5:
            k, axis = random.randrange(4), random.choice((-2, -1))
            im = np.flip(np.rot90(im, k, axes=(-2, -1)), axis)
            gt = np.flip(np.rot90(gt, k, axes=(-2, -1)), axis)
        elif choice > .25:
            angle = random.randrange(-20, 20)
            im = rotate(im, angle, axes=(-2, -1), reshape=False, order=3)
            gt = rotate(gt, angle, axes=(-2, -1), reshape=False, order=0)
    im = resize_plane(im, size, 3)
    gt = resize_plane(gt, size, 0)
    return im, gt


def depth_patch(im, gt, depth):
    """只在同一个真实病例/相位内部取连续块；短体在尾部补零。"""
    d = im.shape[0]
    start = random.randrange(d - depth + 1) if d > depth else 0
    im, gt = im[start:start + depth], gt[start:start + depth]
    pad = ((0, max(0, depth - len(im))), (0, 0), (0, 0))
    return np.pad(im, pad), np.pad(gt, pad)


class ACDCSlices(Dataset):
    def __init__(self, root, names, size):
        self.root, self.names, self.size = root, names, size
        self.first_load = new_load_flag()

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        im, gt = read_acdc(self.root / "train" / self.names[i], 2, flag=self.first_load)
        im, gt = paired_transform(im, gt, self.size)
        return torch.from_numpy(np.ascontiguousarray(im, dtype=np.float32))[None], torch.from_numpy(np.ascontiguousarray(gt, dtype=np.int64))


class VolumePatches(Dataset):
    def __init__(self, source, cases, size, depth, repeats):
        self.source, self.cases = source, list(cases)
        self.size, self.depth, self.repeats = size, depth, repeats

    def __len__(self):
        return len(self.cases) * self.repeats

    def __getitem__(self, i):
        im, gt = self.source(self.cases[i % len(self.cases)])
        im, gt = depth_patch(im, gt, self.depth)
        im, gt = paired_transform(im, gt, self.size)
        return torch.from_numpy(np.ascontiguousarray(im, dtype=np.float32))[None], torch.from_numpy(np.ascontiguousarray(gt, dtype=np.int64))


class DataProtocol:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root, self.lists = Path(cfg["root"]), Path(cfg["list_dir"])
        self.dataset, self.dim = cfg["dataset"], cfg["model_dim"]
        if self.dataset == "synapse":
            tr, te, tr_root, te_root = verify_split(self.root, self.lists, cfg["volume_root"], cfg["train_root"])
            self.train_names, self.test_names = tr, te
            self.train_root, self.test_root = tr_root, te_root
            self.train_cases = sorted({n.split("_slice")[0] for n in tr})
            self.classes = CLASSES
            self.raw = Path(cfg["raw_root"])
            self.valid_names = []
            if self.dim == "3d":
                for case in self.train_cases:
                    raw_paths(self.raw, case)
        else:
            self.classes = ACDC_CLASSES
            self.train_names, self.valid_names, self.test_names = [
                acdc_list(self.root, self.lists, s) for s in ("train", "valid", "test")]
            patient_sets = [{patient(n) for n in names} for names in (self.train_names, self.valid_names, self.test_names)]
            if any(patient_sets[i] & patient_sets[j] for i in range(3) for j in range(i+1,3)):
                raise ValueError("ACDC patient leakage between splits")
            self.train_groups = acdc_groups(self.train_names) if self.dim == "3d" else {}
            self.valid_groups = acdc_groups(self.valid_names)
            self.train_cases = sorted(patient_sets[0])
            self.train_flag = new_load_flag()
            self.valid_flag = new_load_flag()
            self.acdc_train_volume = Path(cfg["acdc_train_volume_root"]) if cfg["acdc_train_volume_root"] else None
            self.acdc_valid_volume = Path(cfg["acdc_valid_volume_root"]) if cfg["acdc_valid_volume_root"] else None
            if self.dim == "3d":
                if (self.acdc_train_volume is None or self.acdc_valid_volume is None) and not cfg["confirm_acdc_volume"]:
                    raise ValueError("Set ACDC_TRAIN_VOLUME_ROOT and ACDC_VALID_VOLUME_ROOT, or CONFIRM_ACDC_VOLUME=1 after verifying complete listed ED/ES volumes")
                for directory, groups in ((self.acdc_train_volume,self.train_groups),(self.acdc_valid_volume,self.valid_groups)):
                    if directory is not None:
                        for case in groups:
                            path = directory / (case + ".npz")
                            if not path.is_file() or not path.stat().st_size:
                                raise FileNotFoundError(path)

    def manifest(self):
        return dict(train=self.train_names, valid=self.valid_names, test=self.test_names,
                    train_cases=self.train_cases, dataset=self.dataset)

    def training(self):
        c = self.cfg
        if self.dim == "2d":
            if self.dataset == "synapse":
                return SynapseTrain(self.train_root, self.train_names, c["img_size"])
            return ACDCSlices(self.root, self.train_names, c["img_size"])
        if self.dataset == "synapse":
            source = self.raw_source
            cases = self.train_cases
        else:
            source = self.acdc_train_source
            cases = self.train_groups
        return VolumePatches(source, cases, c["img_size"], c["patch_depth"], c["patches_per_case"])

    def raw_source(self, case):
        return read_raw_synapse(self.raw, case)

    def acdc_train_source(self, case):
        if self.acdc_train_volume is not None:
            return read_acdc(self.acdc_train_volume/(case+".npz"),3,flag=self.train_flag)
        return stack_acdc(self.root, "train", self.train_groups[case], flag=self.train_flag)

    def evaluation(self, split):
        if self.dataset == "synapse":
            if split != "test":
                raise ValueError("Synapse has no separate validation list")
            for name in self.test_names:
                yield name, *load_volume(self.test_root, name)
        elif split == "valid":
            for name, names in self.valid_groups.items():
                if self.dim == "3d" and self.acdc_valid_volume is not None:
                    yield name, *read_acdc(self.acdc_valid_volume/(name+".npz"),3,flag=self.valid_flag)
                else:
                    yield name, *stack_acdc(self.root, "valid", names,flag=self.valid_flag)
        elif split == "test":
            for name in self.test_names:
                yield Path(name).stem, *read_acdc(self.root / "test" / name, 3)
        else:
            raise ValueError("Unknown evaluation split")
