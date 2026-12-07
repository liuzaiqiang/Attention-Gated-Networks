# Attention U-Net 双维度复现说明（2026-12-07）

## 模型身份
- 2D：保留此前二维 Multi Attention DSV 适配，原作者没有发布该完整二维分割网络；普通 unet_2D.py 不是 Attention U-Net。仅扩展类别数9/4，默认9的历史权重键和形状保持不变。
- 3D：直接实例化原作者 models/networks/unet_CT_multi_att_dsv_3D.py，六个AG及四尺度融合不改，仅配置输入1通道及数据集类别数。该原生文件不在本次修改范围。
- 论文 Adam、公开 CT 配置默认 SGD 的差异提供 OPTIMIZER=sgd|adam，默认SGD；lr=1e-4、weight decay=1e-6、StepLR(250,.5)、feature_scale=4、batch=2、1000 epochs 继承公开配置。Synapse/ACDC为新数据协议，不是作者原实验。

## 运行（项目根）
```bash
bash sh/install_AttentionUNet.sh
# 默认只预检
bash sh/start_train_attention.sh synapse 2d
bash sh/start_train_attention.sh synapse 3d
bash sh/start_train_attention.sh acdc 2d
# 真数据小步训练，非正式验收
RUN_MODE=smoke CUDA_VISIBLE_DEVICES=0 bash sh/start_train_attention.sh synapse 3d
# 预先确定轮数，不用测试集选权重
RUN_MODE=train CUDA_VISIBLE_DEVICES=0 MAX_EPOCHS=300 BATCH_SIZE=2 bash sh/run_attention_queue.sh synapse 2d 1234 2222 3407
RUN_MODE=train CUDA_VISIBLE_DEVICES=0 IMG_SIZE=160 PATCH_DEPTH=32 PATCHES_PER_CASE=16 BATCH_SIZE=2 MAX_EPOCHS=300 bash sh/run_attention_queue.sh synapse 3d 1234 2222 3407
# 历史兼容模式：测试集选优存在偏差
RUN_MODE=train SYNAPSE_SELECTION=legacy SYNAPSE_TOPK_ENABLED=1 SYNAPSE_TOPK_SIZE=5 SYNAPSE_TOPK_DICE_THRESHOLD=75 SAVE_LAST=1 bash sh/run_attention_queue.sh synapse 3d 1234 2222 3407
RUN_MODE=train CUDA_VISIBLE_DEVICES=0 MAX_EPOCHS=300 SAVE_LAST=1 bash sh/run_attention_queue.sh acdc 2d 1234 2222 3407
# ACDC 3D：提供共享目录中的完整体 NPZ（img/label）
ACDC_TRAIN_VOLUME_ROOT=/actual/train_volumes ACDC_VALID_VOLUME_ROOT=/actual/valid_volumes RUN_MODE=train bash sh/run_attention_queue.sh acdc 3d 1234 2222 3407
# 或核实切片覆盖完整 ED/ES 体后，才启用重组
CONFIRM_ACDC_VOLUME=1 RUN_MODE=train bash sh/run_attention_queue.sh acdc 3d 1234 2222 3407
# 新入口生成的权重
CKPT=/actual/run/last.pth SAVE_PNG=1 bash sh/start_test_attention.sh synapse 3d
CKPT=/actual/run/best.pth SAVE_PNG=1 bash sh/start_test_attention.sh acdc 2d
```
旧 Synapse 三个脚本仍兼容原2D训练及权重，默认历史 test 选优；新入口明确数据集和维度。无需预训练，现有环境安装器保留。CONDA_BASE、CONDA_ENV_PREFIX、DATA_ROOT、SYNAPSE_ROOT、ACDC_ROOT、LIST_DIR、OUTPUT_ROOT、QUEUE_LOG_ROOT、IMG_SIZE、PATCH_DEPTH、PATCHES_PER_CASE、BATCH_SIZE、MAX_EPOCHS、BASE_LR、WEIGHT_DECAY、LR_DECAY_ITERS、FEATURE_SCALE、NUM_WORKERS、OPTIMIZER 均可覆盖。

## 数据
Synapse 固定18/12。2D train_npz、test_vol_h5；3D从公共原始 TrainSet/img、label 的 NIfTI 读取 train.txt 中18病例，默认路径依 EMCAD 参考代码，SYNAPSE_RAW_ROOT可覆盖。CT按[-125,275]窗归一化，转D,H,W。未确认服务器有这些文件；缺失即报错，不复制单切片伪造3D。连续深度块默认32×160×160，每病例每轮16个随机块；短体尾部补零标签背景；同步平面增强。推理沿深度50%重叠，logits求和后argmax（等价平均），恢复原网格。默认块大小、采样次数是工程选择，不是论文原配置。
ACDC按EMCAD train/valid/test、lists_ACDC，img/label；病例整数ID检查患者泄漏，ED/ES分别分组，整数层号排序，拒绝缺层。1304/182/40是此前记录，实际以名单为准。完整体NPZ接口约定case_XXX_volume_ED/ES.npz，不声称这些目录已存在。切片重建3D前须确认无首尾裁切，连续不等于完整。2D验证也按参考名单重组，其覆盖范围仍需核实。无物理spacing核验，距离为网格单位，不声称mm。

## 选优和日志
- Synapse 默认SYNAPSE_SELECTION=fixed：不对12例作训练内推理或选优，固定轮次最后权重必存last.pth（即使SAVE_LAST=0）；无独立验证名单，故此模式没有TopN/逐轮验证Dice。测试后另存带八器官Dice及HD95的同权重副本，不删除原last，不按测试结果回选epoch或seed。
- SYNAPSE_SELECTION=legacy 显式复用12例逐轮Dice、TopN、Aorta/GB/KL/KR/Liver/PC/SP/SM命名，SAVE_LAST=1另存最后一轮；关闭TopN保留best.pth。这是历史比较口径，违反独立测试原则，不能作为独立测试结果。
- ACDC每轮valid Dice，保留best.pth，低于ACDC_BEST_DICE_THRESHOLD仍保存验证最优（门槛只标记）；SAVE_LAST可选。test不参与选优。
- 后台 nohup，种子重复允许，队列独立无同卡锁；PID/退出码/summary.tsv/每任务log，秒级+随机目录，QUEUE_TEST_ENABLED=1可训练后复测固定或已选权重；CONTINUE_ON_ERROR=1才继续失败种子。停止queue PID发送TERM给当前进程组。
- config.json、split_manifest.json、run_metadata.json、complexity.json、training_history.csv、每epoch日志；选优模式器官Dice；独立测试逐病例/相位/器官Dice、HD95、IoU、ASSD、汇总、CSV/JSON、NPZ、可选PNG和研究诊断，位于权重同目录test_results/时间戳随机后缀/，复制test.log。Synapse染色延续旧代码；ACDC新增三类染色，尚未对照。历史空类规则GT空预测非空Dice=1等存在缺陷，主指标标记legacy，研究诊断另给统一指标；新入口置信度统计暂不可用。3D每块与2D每片MACs/推理时间不能直接比较。不支持断点恢复；不声称Polyp等已适配。

## 验收
参考EMCAD commit 95073da7dd511e2e1f874fa105f4c0e5ea741447，改造基线 dcccdb1a48a7aad3221a076e4125db4e2bafffcb。
```bash
conda activate AttentionUNet
python -m unittest discover -s tests -p 'test_attention_dual.py' -v
bash -n sh/run_attention_queue.sh
```
新增合成数据回归测试：分组缺层、窗口覆盖、两维度真实网络9/4输出及AG梯度、预测恢复。未执行这些测试、环境安装和真实GPU/数据验收，均不能宣称已通过。先执行smoke，再决定正式训练。
