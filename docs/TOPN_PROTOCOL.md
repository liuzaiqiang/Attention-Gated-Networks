# Synapse 专用动态 TopN（最新范围，覆盖此前原生3D版本）
仅 train_synapse.py 使用 TopN。ACDC、原生3D、其他数据集恢复原来的周期保存，不再于训练期间完整测试，不新增数据集适配，不提供 TopN 参数。
参考 EMCAD 固定 Commit 49ad12e699e2b0366a2be9d3d490ed4f9c1f3885：18个训练病例切片，12个 test_vol 病例逐轮计算 Dice；达到门槛且榜未满或严格超过榜尾才在同12例上再次完整推理并计算 Dice、HD95、IoU、ASD。排名仅依据第一轮 Dice，满榜持平不替换。入榜文件 epoch_007_dice_80.0000_hd95_12.3456.pth；最多N份，历史 CSV/JSONL 保留，manifest 原子发布后删除淘汰权重。关闭时保存 best.pth。
Synapse 是作者3D Multi Attention DSV 的明确二维工程适配，并非原作者的已发表 Synapse 实验。使用原作者 GridAttentionBlock2D（显式二维下采样），三级双门、最浅跳连无门、四尺度分类融合、原作者 Dice公式/SGD/StepLR 默认值；使用 EMCAD NPZ/H5 输入、同步增强、插值恢复以及指标空类规则。HD95/ASD 为体素网格单位。历史空类规则（GT空、预测非空返回Dice1等）存在缺陷，保留是为同口径比较，不宣称该规则医学合理。
验证和完整测试均 eval/inference_mode，前后比较参数及缓冲区 SHA256，不调用 optimizer、不反传。固定学习率调度不读取评价结果。12例参与 checkpoint 选择，不能称为独立测试集。
sh/start_train_synapse.sh 是唯一含 SYNAPSE_TOPK_ENABLED、SYNAPSE_TOPK_SIZE、SYNAPSE_TOPK_DICE_THRESHOLD 的 Shell，默认1/6/0，默认 RUN_MODE=preflight，仅核对列表18/12病例及文件存在性。RUN_MODE=train 才正式启动；真实数据与GPU尚未验收。新入口不支持恢复训练。其他所有启动脚本没有 TopN 参数。

2026-12-07：文件名改为两位小数并追加八器官 Dice；SAVE_LAST 默认0，启用后保存 last_epoch_* 指标文件，与榜单相互独立；最终轮同时入榜时复用完整评价。原18/12及空类规则不变。
