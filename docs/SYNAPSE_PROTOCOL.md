# Synapse 划分补充（2026-12-04）
用户要求优先原作者协议：标准 18 训练病例/12 评价病例，不自行从 18 个病例额外拆验证集；如果原作者明确另拆则保留。当前原作者 Attention-Gated-Networks 没有 Synapse 入口或官方划分配置，不能冒称其原作者采用了该协议。本次没有新增或修改 Synapse 划分。未来工程适配若用 12 个病例选择权重，应在论文标注为历史复现协议，不能宣称独立测试估计。原生 NIfTI 的 train/validation/test 分离不受此 Synapse 专项规则影响。

## TopN 补充
当前 Attention U-Net 分支仍未实现 Synapse NPZ/H5 适配，因此并不存在运行中的12病例评价，也不能声称已经实际验证不更新参数。后续 Synapse 接入时应复用 readonly_evaluation，逐轮 12 病例 Dice，入榜后同12病例完整评价，排名仅按 Dice，测试阶段禁止梯度和参数/缓冲区变化。该历史协议下的12例仍参与 checkpoint 选择，不能称为独立测试。当前原生 NIfTI 有独立 validation 与 test，test 指标仅用于记录而不参与榜单排序或训练调度。
