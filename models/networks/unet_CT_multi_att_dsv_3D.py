import torch.nn as nn
import torch
from .utils import UnetConv3, UnetUp3_CT, UnetGridGatingSignal3, UnetDsv3
import torch.nn.functional as F
from models.networks_other import init_weights
from models.layers.grid_attention_layer import GridAttentionBlock3D


class unet_CT_multi_att_dsv_3D(nn.Module):

    def __init__(self, feature_scale=4, n_classes=21, is_deconv=True, in_channels=3,
                 nonlocal_mode='concatenation', attention_dsample=(2,2,2), is_batchnorm=True):
        super(unet_CT_multi_att_dsv_3D, self).__init__()
        self.is_deconv = is_deconv
        self.in_channels = in_channels
        self.is_batchnorm = is_batchnorm
        self.feature_scale = feature_scale

        # 这是整个模型的基础通道表，五个元素分别对应四级编码器和中心层。它描述的是每个位置特征向量的长度，而不是图像宽高、器官数量或批次大小。下方代码才根据 feature_scale 得到实际通道数，因此阅读模型参数量时不要把这些基础数字直接当作实际使用的宽度。通道越多，卷积权重通常随输入与输出通道乘积增大，编码特征和梯度也会消耗更多显存。对于当前原生配置 feature_scale=4，真实宽度是十六、三十二、六十四、一百二十八、二百五十六。这张表还决定解码器和注意力投影的接口，任何更改都会影响旧权重的张量形状以及科研复现的公平性。此处保持原作者实现，不为追求指标或节省显存擅自缩减。
        filters = [64, 128, 256, 512, 1024]
        # 这一行遍历上面的基础通道表，对每个通道数除以 feature_scale 再转成整数。它是网络宽度缩放，不是空间分辨率缩放，也不是每个卷积的步长。以默认四为例，第一个六十四变成十六，最后一个一千零二十四变成二百五十六。改变该值会同步改变编码器、解码器、注意力门的输入和输出维度，所以测试阶段必须使用与训练时相同的 feature_scale。整数转换是向零截断，任意非整除值可能产生不对称通道配置甚至零通道，应在启动前审查参数是否合法。与 EMCAD 选择编码器变体类似，这个超参数应进入权重目录和有效配置，防止同名文件实际对应不同网络。这里没有添加新的网络计算，也不会因为 GPU 显存不足自动改变原作者设置。
        filters = [int(x / self.feature_scale) for x in filters]

        # downsampling
        self.conv1 = UnetConv3(self.in_channels, filters[0], self.is_batchnorm, kernel_size=(3,3,3), padding_size=(1,1,1))
        self.maxpool1 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv2 = UnetConv3(filters[0], filters[1], self.is_batchnorm, kernel_size=(3,3,3), padding_size=(1,1,1))
        self.maxpool2 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv3 = UnetConv3(filters[1], filters[2], self.is_batchnorm, kernel_size=(3,3,3), padding_size=(1,1,1))
        self.maxpool3 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv4 = UnetConv3(filters[2], filters[3], self.is_batchnorm, kernel_size=(3,3,3), padding_size=(1,1,1))
        self.maxpool4 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.center = UnetConv3(filters[3], filters[4], self.is_batchnorm, kernel_size=(3,3,3), padding_size=(1,1,1))
        self.gating = UnetGridGatingSignal3(filters[4], filters[4], kernel_size=(1, 1, 1), is_batchnorm=self.is_batchnorm)

        # attention blocks
        self.attentionblock2 = MultiAttentionBlock(in_size=filters[1], gate_size=filters[2], inter_size=filters[1],
                                                   nonlocal_mode=nonlocal_mode, sub_sample_factor= attention_dsample)
        self.attentionblock3 = MultiAttentionBlock(in_size=filters[2], gate_size=filters[3], inter_size=filters[2],
                                                   nonlocal_mode=nonlocal_mode, sub_sample_factor= attention_dsample)
        self.attentionblock4 = MultiAttentionBlock(in_size=filters[3], gate_size=filters[4], inter_size=filters[3],
                                                   nonlocal_mode=nonlocal_mode, sub_sample_factor= attention_dsample)

        # upsampling
        self.up_concat4 = UnetUp3_CT(filters[4], filters[3], is_batchnorm)
        self.up_concat3 = UnetUp3_CT(filters[3], filters[2], is_batchnorm)
        self.up_concat2 = UnetUp3_CT(filters[2], filters[1], is_batchnorm)
        self.up_concat1 = UnetUp3_CT(filters[1], filters[0], is_batchnorm)

        # deep supervision
        self.dsv4 = UnetDsv3(in_size=filters[3], out_size=n_classes, scale_factor=8)
        self.dsv3 = UnetDsv3(in_size=filters[2], out_size=n_classes, scale_factor=4)
        self.dsv2 = UnetDsv3(in_size=filters[1], out_size=n_classes, scale_factor=2)
        self.dsv1 = nn.Conv3d(in_channels=filters[0], out_channels=n_classes, kernel_size=1)

        # final conv (without any concat)
        self.final = nn.Conv3d(n_classes*4, n_classes, 1)

        # initialise weights
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                init_weights(m, init_type='kaiming')
            elif isinstance(m, nn.BatchNorm3d):
                init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        # Feature Extraction
        conv1 = self.conv1(inputs)
        maxpool1 = self.maxpool1(conv1)

        conv2 = self.conv2(maxpool1)
        maxpool2 = self.maxpool2(conv2)

        conv3 = self.conv3(maxpool2)
        maxpool3 = self.maxpool3(conv3)

        conv4 = self.conv4(maxpool3)
        maxpool4 = self.maxpool4(conv4)

        # Gating Signal Generation
        # 四次池化完成后，maxpool4 是最深尺度的编码特征。中心模块通过双卷积进一步形成语义表达，不再在这里执行额外池化。对于三个空间轴均可被十六整除的输入，中心分辨率是原始尺寸的十六分之一；例如原生配置一百六十乘一百六十乘九十六会得到十乘十乘六，通道数在 feature_scale=4 时为二百五十六。中心特征同时流向门控信号生成和最深一级解码器，因此它不只是 U 形网络的底部节点，也是条件语义的来源。这里的空间大小必须能支持卷积和后续插值；若直接把二维切片扩展为深度一的三维张量，前面的池化就可能失败。不能把中心特征误认为已经完成分割的概率图，也不能为了减少显存随意删除该层。
        center = self.center(maxpool4)
        # 这一步从中心层特征生成条件门控信号，作用是为最深一级跳跃连接提供更抽象的上下文。UnetGridGatingSignal3 内部使用一乘一三维卷积等操作，它改变或重组通道表达，而不是直接输出器官标签。gating 和被筛选的 conv4 空间尺寸不一定相同，真正的对齐发生在 GridAttentionBlock3D 内部，对 phi 投影结果做插值，使其能与 theta 投影相加。该信号在训练和测试均由输入图像产生，不读取真实标签，因此没有使用 GT 指导推理的问题。阅读这里时应区分 gating signal 与 attention coefficient：前者通常是多通道语义张量，后者才是注意力门根据两路特征计算出的空间权重。后续两个门不复用这个变量，而使用上一层解码器输出作为条件，这是原生变体的具体结构。
        gating = self.gating(center)

        # Attention Mechanism
        # Upscaling Part (Decoder)
        # 这里真正执行最深层注意力跳跃连接，而不是仅在构造函数里定义模块。conv4 是待筛选的编码特征，gating 提供来自中心层的语义条件；MultiAttentionBlock 内部两个独立 GridAttentionBlock3D 分别计算加性投影、空间系数与加权特征，再合并两路输出。g_conv4 用于后续解码器拼接，att4 记录两路门控系数，原始 forward 并没有将它当作额外监督目标。以默认通道配置而言 conv4 有一百二十八通道，gating 有二百五十六通道，门控投影把二者映射到兼容的中间空间。这里的返回元组并非两个独立分割预测头，不能把 att4 当成概率分割图计算 Dice。真实的前反向验收应确认该模块确实执行且其关键参数获得有限梯度。
        g_conv4, att4 = self.attentionblock4(conv4, gating)
        up4 = self.up_concat4(g_conv4, center)
        # 第三层跳跃连接使用 conv3 作为待筛选特征，并使用刚刚得到的 up4 作为语义门控信号。相比最深门控，当前条件已经包含中心特征与上一尺度编码信息的融合结果，因此会随解码过程逐级更新。默认情况下 conv3 为六十四通道，up4 为一百二十八通道，二者的空间尺寸和通道不同，不能直接相乘。注意力模块先进行投影和插值，再得到空间系数并加权。g_conv3 仍是多通道中间特征，不是类别图；att3 仅提供解释性中间信息。若你在未来将该模型适配到二维 Synapse，应保留这一级使用上一解码输出作为条件的逻辑，而不是把所有门都接到同一个中心特征。这个连接差异可能改变模型表达能力，属于需要明确披露的结构改动。
        g_conv3, att3 = self.attentionblock3(conv3, up4)
        up3 = self.up_concat3(g_conv3, up4)
        # 这一行处理第二级编码特征，空间分辨率更高，通常保留更多局部边界与小结构信息。条件信号来自 up3，已经融合了更深两级的上下文。默认 conv2 为三十二通道，up3 为六十四通道，注意力模块通过投影与插值建立逐位置对应关系，再由两个独立门控输出经过卷积融合得到 g_conv2。高分辨率门控并不保证小器官分割准确，因为学习到的系数也可能错误压低真实前景；应在真实测试时结合掩膜和误差图分析，而不是凭注意力图颜色判断。att2 不是 GT、不是分割类别，也不需要在这里硬阈值化。对于公平复现，这一级原本存在的门必须保留，不能因计算量或结果不理想而偷偷禁用。关键梯度也应从最终损失经解码器传到本模块。
        g_conv2, att2 = self.attentionblock2(conv2, up3)
        up2 = self.up_concat2(g_conv2, up3)
        # 最浅一级解码器直接使用 conv1 和 up2 融合，没有额外调用 Attention Gate。这个位置是原生 Multi Attention DSV 网络的设计边界，并非作者漏写了第四个门。conv1 保留全尺寸浅层特征，up2 提供更深语义与已经筛选过的上游信息，通过上采样和通道拼接恢复全分辨率。默认输出十六通道，为后续一乘一类别卷积提供输入。若加入额外注意力门，就会改变原模型的参数、计算量和训练路径，不能作为同名公平复现而不说明。这里与 EMCAD 的某些跨尺度融合逻辑不同，不应机械照搬其所有注意力结构。需要关注的是输入空间对齐以及解码器是否真正使用两个分支，不能为了消除 shape 报错而将其中一个分支直接丢弃。后续可视化也要用最终预测，而不是这一级中间特征。
        up1 = self.up_concat1(conv1, up2)

        # Deep Supervision
        dsv4 = self.dsv4(up4)
        dsv3 = self.dsv3(up3)
        dsv2 = self.dsv2(up2)
        dsv1 = self.dsv1(up1)
        # 这是四尺度分类图真正融合的位置。dsv1 到 dsv4 均已通过各自的分类投影和必要的插值恢复到同一空间尺寸，每个张量具有 n_classes 通道。沿通道维 dim=1 拼接后得到四倍类别通道数，再由 final 的一乘一三维卷积学习尺度间与类别通道间的线性组合，输出恰好 n_classes 通道的最终 logits。它不是简单平均四个概率图，也不是只取最后一个输出，更不是四个头各自计算独立损失。当前原始 forward 返回融合后的单个 Tensor，训练损失沿这个融合层把梯度传到四条分支。测试时应在最终类别维执行 softmax 或 argmax，不能把四张中间图独立阈值化后随意拼接。对照 EMCAD 时必须保留这种区别，否则你实际训练的便不是原作者所提供的目标网络。
        final = self.final(torch.cat([dsv1,dsv2,dsv3,dsv4], dim=1))

        # 将融合后的最终 logits 返回给训练或推理封装。这个张量仍然是未经过 softmax 的实值类别响应，可以包含正负数，通道维的长度等于当前任务配置的类别数量。对于原生四分类示例，它的形状为批次、四类别和三个空间轴；每个位置上的四个值需要由后续损失或推理函数解释。不要把此处返回值误认为概率，也不要在网络 forward 中额外加入 argmax，因为 argmax 会破坏训练损失需要的可微路径。原作者的 SoftDiceLoss 内部执行 softmax，推理封装另行转换成类别掩膜，因此这里保持 logits 接口才能避免重复概率激活。对比模型最终保存的掩膜应与实际评价一致，而不是在这个返回之前人工修补边界。多预测头的内部实现和外部返回协议必须分开理解。
        return final


    @staticmethod
    def apply_argmax_softmax(pred):
        # 这一行对最终 logits 的类别维进行 softmax，使同一空间位置上所有类别概率之和为一。变量名 log_p 容易令人误解，但当前调用的是 softmax 而不是 log_softmax，因此得到的是普通概率而非对数概率。dim=1 是因为模型采用批次、类别、空间轴的排列方式；若误把 dim 写成空间维，概率会在不同体素之间归一化，破坏多分类语义。该静态方法供推理封装使用，后续仍需要 argmax 得到离散类别编号。不能在训练损失前无条件调用这个方法，因为原 SoftDiceLoss 本身已经使用 softmax，再调用会形成重复激活并改变梯度。二分类若改成单通道 logits 也不能用这个接口直接归一化，因为单通道 softmax 恒为一。这里完全保留原作者多分类计算，只补充说明。
        log_p = F.softmax(pred, dim=1)

        return log_p


class MultiAttentionBlock(nn.Module):
    def __init__(self, in_size, gate_size, inter_size, nonlocal_mode, sub_sample_factor):
        super(MultiAttentionBlock, self).__init__()
        self.gate_block_1 = GridAttentionBlock3D(in_channels=in_size, gating_channels=gate_size,
                                                 inter_channels=inter_size, mode=nonlocal_mode,
                                                 sub_sample_factor= sub_sample_factor)
        self.gate_block_2 = GridAttentionBlock3D(in_channels=in_size, gating_channels=gate_size,
                                                 inter_channels=inter_size, mode=nonlocal_mode,
                                                 sub_sample_factor=sub_sample_factor)
        self.combine_gates = nn.Sequential(nn.Conv3d(in_size*2, in_size, kernel_size=1, stride=1, padding=0),
                                           nn.BatchNorm3d(in_size),
                                           nn.ReLU(inplace=True)
                                           )

        # initialise the blocks
        for m in self.children():
            if m.__class__.__name__.find('GridAttentionBlock3D') != -1: continue
            init_weights(m, init_type='kaiming')

    def forward(self, input, gating_signal):
        gate_1, attention_1 = self.gate_block_1(input, gating_signal)
        gate_2, attention_2 = self.gate_block_2(input, gating_signal)

        return self.combine_gates(torch.cat([gate_1, gate_2], 1)), torch.cat([attention_1, attention_2], 1)


