# 动态 TopN 与只读评价
参考 EMCAD_20261117 的 261129_DySampledtscy_PointRendkndxh，固定 Commit 49ad12e699e2b0366a2be9d3d490ed4f9c1f3885。参考文件 trainer.py、utils/synapse_candidate_selection.py、train_synapse.py、utils/utils.py、sh/start_train_synapse.sh。
## 区别与共同点
EMCAD 每轮在 test_vol 的12病例上做 Dice，入榜才再次推理并计算 Dice、HD95、IoU、ASD；它按 rank_dice 排名，满榜严格超过末位，阈值含等号，持平不替换满榜末位，榜单先原子写入再删被淘汰权重。它的真实文件名含 valdice/valhd95；本项目根据用户要求使用 epoch_007_dice_20.0000_hd95_12.3456.pth，Dice 为百分比。
本仓库当前没有 Synapse NPZ/H5 适配，仅有原生3D NIfTI 训练链路。原生数据有 train/validation/test 三个独立目录，因此每轮完整 validation Dice 排名，入榜后才遍历整个 test；文件名中的 Dice、HD95 是 test 指标，而 rank_dice 是 validation 指标。test 指标不参与榜单排序，不反馈优化器、scheduler、early stopping 或恢复模型。若观察 test 后人为挑选模型，仍然构成测试集选择偏差。
## 防护
legacy 验证、TopN Dice 验证和完整测试全部由 readonly_evaluation 包裹：eval，inference_mode，评估前后参数及全部注册 buffer 字节级 SHA256 比较，恢复每个模块原来的 train/eval 状态。不传 optimizer，不反传、不加载权重，保存权重只拷贝 CPU state_dict，不移动网络设备。检测到状态变化即抛错终止，不继续训练。模型状态校验不等价于数据泄露全面审计。
## 评价定义
原生3D全卷预测新增固定 patch、50%重叠、padding、整幅归一化和 logits 融合；所有原始体素均覆盖，无裁剪边缘。以背景外类别、病例等权宏平均。HD95 和 ASD 为双向表面距离的95百分位和平均，单位体素网格。双方空=Dice/IoU 1，距离0；单边空=Dice/IoU 0，距离以体素图像对角线作有限惩罚（真实距离无定义）。此规则和 EMCAD 历史空类规则不相同；不能将原生指标当成 Synapse 同协议对比。滑窗和空类策略是本次明确选择的工程评价方案，非原作者原样实现，需真实数据验收。
## 参数与文件
TOPN_ENABLED=1，TOPN_SIZE=6，TOPN_DICE_THRESHOLD=0（百分比，原生无既定阈值），运行及预检脚本前部均可配置。预检有效配置记录参数和哈希，启动参数必须一致。关闭只保留 best.pth，无额外完整 test。启用仅保留前N候选，没有周期额外 pth；原始 save_epoch_freq 不再决定保存。TopN 不支持 resume，拒绝已有榜单/运行目录。
validation_metrics.csv 记录每轮排名 Dice；topn_history.csv 与 topn_history.jsonl 记录所有入榜，包括之后淘汰的候选；topn_manifest.json 保存当前榜单。日志还包括各病例指标和 EVAL_READONLY PASS 摘要。
## 验收
新增 tests/test_topn_selection.py 和 tests/test_readonly_evaluation.py，分别用模拟权重测试排名逻辑和小型 BN 网络检查评估状态。真实原生数据、GPU、Synapse 仍未验收；不能宣称已有12病例无更新运行证据。原生训练启动保护保持启用。

本地新增单元测试4项实际 PASS，四份 Python 文件 Git Blob 与远程一致；详细验收边界见 SMOKE_TEST_REPORT.md。
