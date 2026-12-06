# Attention-Gated-Networks 初步审计（未验收）
目标基线 eee4881fdc31920efd873773e0b744df8dacbfb6，EMCAD 只读参考 49ad12e699e2b0366a2be9d3d490ed4f9c1f3885。
论文：Oktay 等，Attention U-Net: Learning Where to Look for the Pancreas，MIDL 2018，https://openreview.net/forum?id=Skft7cijM ；扩展论文 Schlemper 等，Medical Image Analysis 53, 197–207 (2019)，https://doi.org/10.1016/j.media.2019.01.012 。官方仓库 https://github.com/ozan-oktay/Attention-Gated-Networks 。
## 已检查
- models/networks/__init__.py: 注意力门控 U-Net 的三个注册变体只有 3D。普通 unet_2D 不等于 Attention U-Net。不得用普通 U-Net 冒充二维注意力基线。
- models/networks/unet_CT_multi_att_dsv_3D.py: feature_scale=4 时通道 16/32/64/128/256；四级 MaxPool3d；三个注意力跳连，每处两路门控；最浅跳连不使用 AG；四个尺度分类图拼接后 1×1×1 卷积生成最终 logits。原 forward 不返回四个独立监督头，不应套用 EMCAD 的多头损失。
- configs/config_unet_ct_multi_att_dsv.json: 3D 160×160×96、batch 2、1000 epochs、lr 1e-4、weight decay 1e-6、step 250、dice_loss；models/utils.py 默认 SGD momentum .9/Nesterov；models/networks_other.py StepLR gamma .5。原配置键 acdc_sax 与 CT 目录名 ken_abdominal_ct 不一致，真实任务来源需核实。
- 原分支没有 sh/，无 Synapse/ColonDB 加载器或专用训练入口。适配不等于原文复现。
## 问题台账（静态发现，非最终数量）
P0：训练逐轮遍历 test；推理配置可能随机初始化；显式分割权重原来 strict=False；旧 scalar loss 索引可能中断。已提交修复，未运行验证。
P1：旧 volatile 不关闭梯度；旧 nibabel API；旧 np.float；已提交兼容补丁，未运行验证。
P0 待处理：独立患者级划分和统一评价，原 validation.py 固定心脏类名、dx=2.00、逐切片最大距离且硬编码方向，不能当作 Synapse HD95 或真实医学空间输出。
P1 待处理：原 loader 通过排序配对、按时钟重置种子；预训练解析接入、依赖 torchsample、完整评估及权重管理。
P2：原始绝对数据路径已改为共享根相对配置；输出路径、Shell、日志及统计仍未完成。
P3：全项目逐行注释和性能评估未完成。
参考 EMCAD trainer.py inference 和 evaluate_full_validation_metrics 都读取 test_vol 作为验证；不得复制此选择协议。Synapse 映射按用户要求 1 aorta, 2 gallbladder, 3 left kidney, 4 right kidney, 5 liver, 6 pancreas, 7 spleen, 8 stomach；未对真实标签核验。染色尚未适配。

## 2026-12-07 增量结论
保留现有18/12、核心模型和超参数；增加诊断与输出，12例筛权重属于非独立选择协议。原作者无 Synapse 专属指标。染色采用 EMCAD 同一接口但未做真实像素对照。见根目录 20261207_科研复现专项审计.md。
