# 原始配置与实际适配状态
基线 configs/config_unet_ct_multi_att_dsv.json：3D、1输入/4输出、feature_scale=4、160×160×96、batch 2、1000 epochs、每10 epoch保存一次、lr 1e-4、weight_decay 1e-6、dice_loss；models/utils.py 默认 SGD momentum 0.9 Nesterov=True；StepLR step_size=250 gamma=0.5。此为原作者仓库中的配置，不代表 Synapse 或 ColonDB 官方最优配置。
原生注意力网络没有强制 ImageNet 编码器预训练，采用代码中的 Kaiming 初始化；显式提供分割权重时严格加载，默认相对路径以共享 pretrained_pth 为根，绝对路径原样解析。完整训练 checkpoint 应留在独立 run 中。
训练只读取 train 和 validation，移除逐轮 test；原生周期保存仍在，独立验证最优/TopN、断点完整恢复未实现。原作者数据增强与损失未调整。未确认原 CT 数据的真实标签映射、划分和物理间距。正式二维统一协议未实现。依赖和 GPU 尚未实测。

## 2026-12-07
SAVE_LAST=0；QUEUE_TEST_ENABLED=0；SAVE_PNG=1；RESEARCH_DIAGNOSTICS=1。原模型 SGD、Dice、StepLR 默认配置不变。THOP raw MACs，不乘2；距离单位 voxel-grid。
