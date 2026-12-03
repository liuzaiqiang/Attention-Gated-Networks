# 实验参数打印与持久化
参考 EMCAD 固定 commit 49ad12e699e2b0366a2be9d3d490ed4f9c1f3885 的 sh/start_train_synapse.sh 启动信息与 train_synapse.py config.json。保留已有文件、训练超参数、指标及 TopN 规则，不额外复制 checkpoint。
## Synapse 训练
启动时打印 CLI 参数 STARTUP_ARGS；原 config.json 保存实际路径及全部参数，split_manifest.json 保存准确训练切片与评价病例。新增同目录 run_metadata.json，开始第一轮训练前原子写入并完整打印 RUN_METADATA 到根 logs 的现有详细训练日志。包括实际模型类型、通道、类别、参数总数/可训练参数数（不是 FLOPs）、初始化及预训练状态、实际 SGD 参数组、StepLR 状态、loss 平滑常量、数据加载器设置、增强描述、类别映射、数据数量、两个列表和配置 SHA256、实际设备、PyTorch/CUDA/cuDNN/依赖版本、Conda 路径、主机/系统/进程、Git branch/commit/status、实际 Python argv、RUN_PURPOSE、队列与日志/PID/exitcode 文件绝对路径。未采集完整环境变量、远程仓库认证信息、全部数据内容哈希；Git dirty 状态不等于保存未提交代码。Git/nvidia-smi 不可用时记录查询失败，不猜测版本。
已有逐 step loss/LR、每轮病例 Dice、validation_metrics.csv、TopN 入榜历史 CSV/JSONL/manifest 不重复实现。禁用 TopN 时仍为原 best.pth 机制。RUN_MODE=preflight 只打印参数并检查列表文件，不创建训练权重目录。配置/环境写入失败会报错；模型初始化之前失败的任务仍可从 Shell 日志排查。
## 独立测试
测试命令打印 CLI 参数；加载相邻训练配置后，在推理前建立 test_results/秒级时间戳/test_config.json，保存实际权重 SHA256、大小、训练配置完整快照及哈希、测试列表哈希、病例、模型和运行环境、日志路径。成功后原 metrics.json 写入同目录；不修改训练 config.json 或榜单。相同 12 例复测仍不是独立测试集。
## 原生3D
保留 original_config.json、config.json、preflight.json 及 SHA256 验证。只对已预留的新训练实验补充 run_metadata.json 与完整配置打印，不扩展新数据集、不添加 TopN；历史 resume 的原行为保持。原生验证入口未另行扩展。
## 验收边界
新增元数据工具标准库测试实测通过；本地 PyTorch 2.10.0+cpu 对小型 Conv2d/SGD/StepLR 验证模型、优化器、环境 JSON 可序列化且 torch RNG 状态不变。工具源码及测试与远程树 Git Blob 哈希一致。未执行实际服务器 Conda、真实 GPU/数据及完整训练测试入口，不能把这项工具测试当作端到端验收。
