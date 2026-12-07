# 操作指南（当前仅预检，不是正式训练许可）
在项目根目录，首先确认 git branch --show-current 为 codex_deal_1，git status --short 检查未提交工作。不要使用 reset --hard 覆盖自己的改动。
## 已提供的预检
```bash
python -m unittest discover -s tests -p test_native_run.py -v
bash sh/prepare_native_ct.sh
```
预检脚本以项目上四级 data 为共享根，原配置保留末尾目录名 ken_abdominal_ct；这不是已经核实存在的数据。需确认原生 NIfTI 数据在 train/validation/test/{image,label}，名称一一相同。不能把 Synapse NPZ/H5 或 EMCAD ACDC 切片直接放在该位置冒充原生 NIfTI。
可显式覆盖：
```bash
DATA_ROOT=/实际共享数据根 PRETRAINED_DIR=/实际共享预训练根 bash sh/prepare_native_ct.sh
```
脚本默认使用 nohup 后台执行，终端打印 LOG_FILE、PID_FILE、STATUS_FILE。使用 tail -f 指定 LOG_FILE 查看输出；退出码文件出现后用 cat 查看，0 表示预检成功，非零表示失败。启动器返回 0 仅代表已提交后台任务。Python 输出的独立 run 路径位于日志内，目录包含原配置、有效 config.json 和 preflight.json。原配置不被覆盖。预检不运行模型。
## 原作者历史入口，仅供了解
原训练命令 python train_segmentation.py -c <run>/config.json 会启动完整训练，因此在 GPU、数据、指标和实际模型验收之前不要直接执行。原 validation.py -c <inference-config.json> 只使用 validation，要求 isTrain=false 并指定 checkpoint 的绝对路径或非负 epoch，现有指标和物理空间写入仍不满足正式评价要求。
当前没有通过验收的 Synapse/ColonDB 训练、验证、测试、断点恢复及效果图生成命令。不得使用普通 U-Net 代替注意力 U-Net。原生环境依赖 setup.py 包括历史 torchsample；优先在独立 Conda 环境解决依赖，不能直接污染现有 EMCAD 环境。未验证的依赖版本不写作已成功安装。

## 独立 GPU 环境
从已有 Conda base 执行 `bash sh/install_AttentionUNet.sh`。默认后台运行，查看打印的 install.log 与 exitcode。默认环境 AttentionUNet，Python 3.9、torch 1.13.1+cu117、torchvision 0.14.1+cu117。原作者未固定版本，故为 3090Ti 兼容候选，尚未在服务器安装或运行。安装后实际执行小尺寸三维模型前后向；不能代替真实数据验收。已有同名环境时拒绝改动。

## 原生3D训练目录
直接运行原生 fresh train 的 Python 入口也会调用 claim_training_config，预留或使用尚未启动的预检目录。重复使用同一目录会报错。原生历史 resume 不等价于完整 optimizer checkpoint 恢复。新增后台训练入口 sh/start_train_native_ct.sh，默认因真实数据未验收而拒绝启动；仅在自行完成验收后显式设置 ALLOW_UNVALIDATED_NATIVE_TRAIN=1。该标记不是验收通过证明。Synapse/ColonDB 不适用此脚本。

预留配置在 preflight.json 中保存 SHA256，修改已预留 config.json 后不能继续使用原目录，须从修改后的独立源配置重新预留。旧预留目录若缺少新哈希亦需重新预留；历史文件不删除。历史注意力可视化脚本已移除作者服务器配置与输出硬编码，但原 debug_ct.json 等配置不在仓库，需明确提供 CONFIG，尚未验证可运行。


## 多服务器环境
原生训练、预检和安装仍支持 CONDA_BASE 与 CONDA_ENV_PREFIX；原生训练恢复作者 save_epoch_freq 周期保存，不使用 TopN，不在训练期间访问 test。Synapse 专项另见 TOPN_PROTOCOL.md。

## Synapse 多种子队列
新增 `sh/run_seed_queue.sh`，用法和日志见 [SEED_QUEUE.md](SEED_QUEUE.md)。默认后台预检；明确 `RUN_MODE=train bash sh/run_seed_queue.sh synapse 2222 3407 5678` 才启动训练队列。仅 Synapse，不扩展其他数据集。训练本身仍未完成真实 GPU/数据验收。

## 独立 Synapse 测试与完整种子队列
`CKPT=/绝对路径/权重.pth bash sh/start_test_synapse.sh` 后台测试，使用相邻训练配置、严格恢复网络，复用现有完整评价。`RUN_MODE=train bash sh/run_seed_queue.sh synapse 2222 3407 5678` 默认每个 seed 训练后复测榜首或 best.pth，训练与独立测试全部退出再启动下一 seed。`QUEUE_TEST_ENABLED=0` 可跳过额外复测。见 SEED_QUEUE.md 最新章节。

## 实验溯源
训练开始时打印参数；Synapse 权重目录新增 run_metadata.json，与原 config.json、split_manifest.json 配套；独立测试推理前生成 test_config.json。原生新实验也增加运行环境元数据。详见 [EXPERIMENT_METADATA.md](EXPERIMENT_METADATA.md)。

## 文件加载提示
训练/测试日志搜索 `FILE_LOAD_` 可查真实文件读取结果，成功、部分加载、失败、跳过分别标记。高频数据读取仅首次成功提示，失败始终输出。见 [FILE_LOAD_AUDIT.md](FILE_LOAD_AUDIT.md)。

## 2026-12-07 更新（覆盖旧说明）
在项目根执行 bash sh/install_AttentionUNet.sh；安装完成后 bash sh/start_train_synapse.sh（仅预检）；正式训练由 RUN_MODE=train 显式开启。例：CUDA_VISIBLE_DEVICES=0 MAX_EPOCHS=300 SAVE_LAST=1 SYNAPSE_TOPK_SIZE=5 SYNAPSE_TOPK_DICE_THRESHOLD=75 RUN_MODE=train bash sh/run_seed_queue.sh synapse 1234 1234 1234。测试：CKPT=/absolute/path/epoch_*.pth SAVE_PNG=1 RESEARCH_DIAGNOSTICS=1 bash sh/start_test_synapse.sh（使用实际单一权重路径）。PNG 开销高，可关闭 SAVE_PNG=0，仍保存 NPZ。队列可显式 QUEUE_TEST_ENABLED=1。已存在环境需要安装新增依赖 segmentation-mask-overlay==0.3.4。

### 有限步验收及复杂度
激活安装好的环境，执行 `python -u smoke_synapse.py --batch-size 2 --num-workers 4 --max-train-batches 2`。默认 GPU，独立 SMOKE_TEST 输出；仅真实训练小批次和首个评价病例接口，不能用于调参。已安装旧环境须补装 `pip install segmentation-mask-overlay==0.3.4 thop==0.1.1.post2209072238`。正式训练/独立测试自动保存 complexity.json；测试 metrics.json 包含前向时间（排除首5张）和包含导出总耗时。


## 2026-12-07 双维度入口（新实验优先）
详见 [ATTENTION_DUAL_DIMENSION.md](ATTENTION_DUAL_DIMENSION.md)。新入口必须显式选择 synapse/acdc 与 2d/3d；原生3D直接调用作者网络，2D为工程适配。旧 Synapse 单次、队列和测试脚本保留兼容历史权重。新 Synapse 默认固定轮数且不在训练时用12例选权重；历史TopN需显式 SYNAPSE_SELECTION=legacy。所有新入口尚需真实数据及GPU验收。
