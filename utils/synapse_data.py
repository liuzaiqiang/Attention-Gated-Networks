"""仅 Synapse：严格使用现有18/12列表，不生成或重新划分患者。"""
from pathlib import Path
import random
import re
import h5py
import numpy as np
import torch
from scipy.ndimage import rotate,zoom
from torch.utils.data import Dataset
from utils.file_load_audit import audit_load, new_load_flag, emit

CLASSES=("aorta","gallbladder","left kidney","right kidney","liver","pancreas","spleen","stomach")


def read_list(path, pattern):
    with audit_load("synapse_split_list",path) as info:
        items=Path(path).read_text(encoding="utf-8").splitlines()
        if not items or any(not re.fullmatch(pattern,x) for x in items) or len(set(items))!=len(items):
            raise ValueError("Invalid or duplicate list entries: "+str(path))
        info["entries"]=len(items)
    return items


def verify_split(root, lists, volume_root=None, train_root=None):
    root,lists=Path(root),Path(lists)
    train=read_list(lists/"train.txt",r"case\d+_slice\d+")
    test=read_list(lists/"test_vol.txt",r"case\d+")
    train_cases={x.split("_slice")[0] for x in train}
    if len(train_cases)!=18 or len(test)!=12 or train_cases.intersection(test):
        raise ValueError("Expected exactly 18 train and 12 disjoint evaluation cases")
    train_dir=Path(train_root) if train_root else root/"train_npz"
    vol_dir=Path(volume_root) if volume_root else root/"test_vol_h5"
    for name in train:
        p=train_dir/(name+".npz")
        if not p.is_file() or not p.stat().st_size:
            emit('FAILED','synapse_data_preflight',p,error='missing or empty file')
            raise FileNotFoundError(p)
    for name in test:
        p=vol_dir/(name+".npy.h5")
        if not p.is_file() or not p.stat().st_size:
            emit('FAILED','synapse_data_preflight',p,error='missing or empty file')
            raise FileNotFoundError(p)
    return train,test,train_dir,vol_dir


def check_pair(image,label,ndim):
    if image.ndim!=ndim or image.shape!=label.shape or not image.size:
        raise ValueError("Image/label shape mismatch")
    if not np.isfinite(image).all() or not np.isfinite(label).all() or not np.equal(label,np.floor(label)).all():
        raise ValueError("Invalid image or label")
    if label.min()<0 or label.max()>8:
        raise ValueError("Expected labels 0..8; no automatic remapping")


class SynapseTrain(Dataset):
    def __init__(self,root,names,size):
        self.root,self.names,self.size=Path(root),names,size
        self._first_npz_load=new_load_flag()

    def __len__(self):
        return len(self.names)

    def __getitem__(self,i):
        path=self.root/(self.names[i]+".npz")
        with audit_load("synapse_train_npz",path,flag=self._first_npz_load,scope="first_valid_sample_across_workers") as info:
            with np.load(path,allow_pickle=False) as data:
                image,label=data["image"],data["label"]
            check_pair(image,label,2)
            if not self._first_npz_load.value:
                info.update(image_shape=list(image.shape),label_shape=list(label.shape),
                            image_dtype=str(image.dtype),label_dtype=str(label.dtype))
        # 使用参考 EMCAD 的同步旋转翻转协议；原始 Attention U-Net 未定义 Synapse 增强。
        if random.random()>.5:
            k,axis=np.random.randint(0,4),np.random.randint(0,2)
            image=np.flip(np.rot90(image,k),axis).copy()
            label=np.flip(np.rot90(label,k),axis).copy()
        elif random.random()>.5:
            angle=np.random.randint(-20,20)
            image=rotate(image,angle,order=0,reshape=False)
            label=rotate(label,angle,order=0,reshape=False)
        if image.shape!=(self.size,self.size):
            factors=tuple(self.size/n for n in image.shape)
            image=zoom(image,factors,order=3)
            label=zoom(label,factors,order=0)
        return torch.from_numpy(np.ascontiguousarray(image,dtype=np.float32))[None],torch.from_numpy(np.ascontiguousarray(label,dtype=np.int64))


def load_volume(root,name):
    path=Path(root)/(name+".npy.h5")
    with audit_load("synapse_test_h5",path) as info:
        with h5py.File(path,"r") as data:
            image,label=data["image"][:],data["label"][:]
        check_pair(image,label,3)
        info.update(image_shape=list(image.shape),label_shape=list(label.shape),
                    image_dtype=str(image.dtype),label_dtype=str(label.dtype))
    return image,label
