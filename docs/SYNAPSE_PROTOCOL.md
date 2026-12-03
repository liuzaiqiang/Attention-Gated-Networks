# Synapse 18/12 专项协议
原作者没有 Synapse 实现。本分支新增独立二维工程适配 train_synapse.py，严格使用公共数据目录中已有 train.txt 与 test_vol.txt，不重新划分、不额外从18病例中选验证集。预检要求18个唯一训练患者、12个唯一评价患者，列表无重复且患者不重叠，所有列出文件存在且非空。训练只读取 train_npz，评价只读取 test_vol_h5，标签0..8不重映射。前景名称按 aorta、gallbladder、left kidney、right kidney、liver、pancreas、spleen、stomach。
12例每轮 Dice 和入榜全测均由 readonly_evaluation 管控。不能将使用12例筛权重描述为独立测试。真实文件内容/GPU仍未验收。原生3D/ACDC等没有 TopN，也不扩展其他数据集。参见 TOPN_PROTOCOL.md。
