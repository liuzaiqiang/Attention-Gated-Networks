"""双维度 CPU 合成数据回归；不代表真实数据或 GPU 验收。"""
import unittest
import numpy as np
import torch
from attention_experiment import build, starts, predict
from models.synapse_attention_unet import author_dice_loss
from utils.attention_dual_data import acdc_groups, patient

class DualTests(unittest.TestCase):
    def test_group(self):
        names=["case_001_sliceED_010.npz","case_001_sliceED_009.npz","case_001_sliceES_001.npz"]
        self.assertEqual(acdc_groups(names)["case_001_volume_ED"],[names[1],names[0]])
        self.assertEqual(patient(names[0]),1)
        with self.assertRaises(ValueError):
            acdc_groups(["case_001_sliceED_001.npz","case_001_sliceED_003.npz"])

    def test_window_coverage(self):
        for d in (1,31,32,33,65,97):
            p=max(32,d)
            seen=np.zeros(p,dtype=int)
            for s in starts(p,32):
                seen[s:s+32]+=1
            self.assertTrue((seen>0).all())

    def test_real_models(self):
        torch.set_num_threads(1)
        for dim,shape in (("2d",(2,1,32,32)),("3d",(2,1,32,32,32))):
            for dataset,n in (("synapse",9),("acdc",4)):
                m=build(dict(dataset=dataset,model_dim=dim,feature_scale=16)).train()
                x=torch.randn(shape)
                y=torch.randint(n,(shape[0],*shape[2:]))
                out=m(x)
                self.assertEqual(tuple(out.shape),(shape[0],n,*shape[2:]))
                loss=author_dice_loss(out,y)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for name,p in m.named_parameters() if "attentionblock" in name))

    def test_prediction_shape_and_overlap(self):
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w=torch.nn.Parameter(torch.ones(()))
            def forward(self,x):
                return torch.cat([x*0,x*0+1,x*0,x*0],dim=1)
        m=Toy().eval()
        for dim in ("2d","3d"):
            for d in (7,33,65):
                im=np.ones((d,19,21),np.float32)
                c=dict(dataset="acdc",model_dim=dim,img_size=32,patch_depth=32)
                with torch.inference_mode():
                    p=predict(m,im,c,dict(calls=0,measured_calls=0,forward_seconds=0.))
                self.assertEqual(p.shape,im.shape)
                self.assertTrue((p==1).all())

if __name__ == "__main__":
    unittest.main()
