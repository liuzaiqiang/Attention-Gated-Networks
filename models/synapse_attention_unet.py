"""仅 Synapse 使用的原生 Multi Attention DSV 三维模型的二维工程适配。
保留原作者六个 GridAttention 门、三级门控跳连、最浅层无门、四尺度 logits 融合。
不修改原生三维模型、模型注册表或任何其他数据集。
"""
import torch
from torch import nn
from torch.nn import functional as F
from models.layers.grid_attention_layer import GridAttentionBlock2D
from models.networks_other import init_weights


def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels,out_channels,3,padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        nn.Conv2d(out_channels,out_channels,3,padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))


class MultiAttention2D(nn.Module):
    def __init__(self, channels, gate_channels):
        super().__init__()
        # 原作者 GridAttentionBlock2D 可直接复用，但其默认下采样元组有三个元素；
        # 这里显式传入二维 (2,2)，避免修改公共作者模块。
        self.gate_block_1 = GridAttentionBlock2D(channels, gate_channels, channels,
                                                mode="concatenation", sub_sample_factor=(2,2))
        self.gate_block_2 = GridAttentionBlock2D(channels, gate_channels, channels,
                                                mode="concatenation", sub_sample_factor=(2,2))
        self.combine_gates = nn.Sequential(nn.Conv2d(2*channels,channels,1),
                                          nn.BatchNorm2d(channels), nn.ReLU(inplace=True))

    def forward(self, x, g):
        a, alpha = self.gate_block_1(x,g)
        b, beta = self.gate_block_2(x,g)
        return self.combine_gates(torch.cat((a,b),1)), torch.cat((alpha,beta),1)


class Up2D(nn.Module):
    def __init__(self, deeper, skip):
        super().__init__()
        self.conv = double_conv(deeper+skip,skip)

    def forward(self, skip, deeper):
        up = F.interpolate(deeper,size=skip.shape[-2:],mode="bilinear",align_corners=False)
        return self.conv(torch.cat((skip,up),1))


class SynapseAttentionUNet(nn.Module):
    def __init__(self, feature_scale=4, n_classes=9):
        super().__init__()
        if not isinstance(feature_scale,int) or feature_scale<1 or 64//feature_scale<1:
            raise ValueError("Invalid feature_scale")
        a,b,c,d,e = [v//feature_scale for v in (64,128,256,512,1024)]
        self.conv1,self.conv2 = double_conv(1,a),double_conv(a,b)
        self.conv3,self.conv4 = double_conv(b,c),double_conv(c,d)
        self.center = double_conv(d,e)
        self.pool = nn.MaxPool2d(2)
        self.gating = nn.Sequential(nn.Conv2d(e,e,1),nn.BatchNorm2d(e),nn.ReLU(inplace=True))
        self.attentionblock4 = MultiAttention2D(d,e)
        self.attentionblock3 = MultiAttention2D(c,d)
        self.attentionblock2 = MultiAttention2D(b,c)
        self.up_concat4,self.up_concat3 = Up2D(e,d),Up2D(d,c)
        self.up_concat2,self.up_concat1 = Up2D(c,b),Up2D(b,a)
        self.dsv4,self.dsv3,self.dsv2,self.dsv1 = (nn.Conv2d(k,n_classes,1) for k in (d,c,b,a))
        self.final = nn.Conv2d(4*n_classes,n_classes,1)
        for m in self.modules():
            if isinstance(m,(nn.Conv2d,nn.BatchNorm2d)):
                init_weights(m,init_type="kaiming")

    def forward(self, x):
        if x.ndim!=4 or x.shape[1]!=1 or any(n%16 or n<32 for n in x.shape[-2:]):
            raise ValueError("Expected [B,1,H,W], H/W >=32 and divisible by16")
        c1=self.conv1(x)
        c2=self.conv2(self.pool(c1))
        c3=self.conv3(self.pool(c2))
        c4=self.conv4(self.pool(c3))
        center=self.center(self.pool(c4))
        g4,_=self.attentionblock4(c4,self.gating(center))
        u4=self.up_concat4(g4,center)
        g3,_=self.attentionblock3(c3,u4)
        u3=self.up_concat3(g3,u4)
        g2,_=self.attentionblock2(c2,u3)
        u2=self.up_concat2(g2,u3)
        u1=self.up_concat1(c1,u2)
        # 与原生结构一致：四个分类图恢复原尺寸、拼接、最终 1x1 卷积；只返回最终 logits。
        maps=[self.dsv1(u1)]
        for head,feat in ((self.dsv2,u2),(self.dsv3,u3),(self.dsv4,u4)):
            maps.append(F.interpolate(head(feat),size=u1.shape[-2:],mode="bilinear",align_corners=False))
        return self.final(torch.cat(maps,1))


def author_dice_loss(logits, label):
    """保留原作者 SoftDiceLoss 的逐样本逐类公式和平滑位置，仅替换设备硬编码的 one-hot。"""
    p=logits.softmax(1).flatten(2)
    y=F.one_hot(label,logits.shape[1]).movedim(-1,1).to(dtype=p.dtype).flatten(2)
    inter=(p*y).sum(2)+0.01
    union=p.sum(2)+y.sum(2)+0.01
    return 1-(2*inter/union).mean()
