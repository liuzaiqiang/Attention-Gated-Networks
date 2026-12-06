# Synapse 多种子串行训练

参考 EMCAD_20261117 分支 261129_DySampledtscy_PointRendkndxh 固定 Commit 49ad12e699e2b0366a2be9d3d490ed4f9c1f3885 的 sh/run_seed_queue.sh 和 sh/start_train_synapse.sh。其关键是每个 seed 通过环境变量传给原有启动器，wait 取得实际退出状态后才启动下一任务。当前 Attention U-Net 启动器通过 nohup 包装 Python，故增加内部 --queue-wait 参数，在隔离 shell 中等待其真实后台子任务，而非只等待脚本完成提交。每个种子使用 setsid 独立进程组以支持 TERM 取消。队列本身默认 nohup 后台启动。

## 使用
```bash
# 只预检，不会训练；每个 seed 都是独立的预检。
bash sh/run_seed_queue.sh synapse 2222 3407 5678
# 明确启动长训练：真实 GPU/数据仍须自行验收。
RUN_MODE=train bash sh/run_seed_queue.sh synapse 2222 3407 5678
# 可统一覆盖同一队列的启动参数
CONDA_BASE=/home/mlf/anaconda3 \
CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/AttentionUNet \
CUDA_VISIBLE_DEVICES=0 SYNAPSE_TOPK_SIZE=6 RUN_MODE=train \
bash sh/run_seed_queue.sh synapse 2222 3407 5678
# 某个 seed 非零退出后继续后续种子（最终队列仍报告失败）
CONTINUE_ON_ERROR=1 RUN_MODE=train bash sh/run_seed_queue.sh synapse 2222 3407 5678
```

单次入口仍为 bash sh/start_train_synapse.sh；参数全部保持原有值，队列只覆盖 SEED。RUN_MODE 默认为 preflight，不能误将预检成功当训练完成。拒绝非整数、越界及不存在的 launcher，允许重复种子；仅支持 synapse，不为原生3D、ACDC及其他数据集扩展入口，不增加 TopN。每个真实训练进程仍由 train_synapse.py 负责独立初始化模型、优化器、调度器、seed 路径和 TopN；不修改训练/评价代码，不从上一种子继承权重。每个 seed 仍按现有18/12协议做训练内只读评价及入榜完整测试。当前没有独立 start_test_synapse.sh，队列不擅自新增测试或自动选择权重。

## 日志与状态
默认 logs/seed_queue_synapse_时间_随机串/ 下保存 queue.log、queue.pid、summary.tsv 和 exitcode；单次训练日志 logs/synapse_seed_种子_时间_随机串.log 及其 .pid/.exitcode 仍独立保存。模型路径原有 seed_目录不变。启动命令成功只表示已提交后台队列，查看最终 exitcode 才知道队列结果。summary.tsv 记录已完成、失败或取消的 seed，未启动者无记录；CONTINUE_ON_ERROR 默认为0。RUN_PURPOSE 仅写日志，不参与训练。不同队列可以并行，本脚本不实施跨队列 GPU 锁；请自行避免同一 GPU 重复提交。停止时确认 queue.pid 对应当前队列进程后发送 TERM，队列转发到活跃任务的独立进程组并停止后续任务，不全局杀进程。系统强制 SIGKILL 不保证正常记录退出状态。依赖 Linux Bash 和 util-linux setsid。

## 验收
使用本地模拟 Conda/Python 的 5 项集成测试验证串行、失败停止、失败继续、参数拒绝和 TERM 停止。未运行用户服务器实际 GPU、真实训练或数据。使用 python -m unittest discover -s tests -p test_seed_queue.py -v 可复验。两个 Shell 文件均经 bash -n 检查。

## 最新修正：训练 + 独立测试串行（覆盖上方旧版限制）
新增 sh/start_test_synapse.sh 和 test_synapse.py。手动测试 CKPT=/绝对路径/权重.pth bash sh/start_test_synapse.sh，nohup 后台，独立 PID、日志、退出码。测试读取训练 config.json、split_manifest.json，严格加载权重并复用现有只读评价，结果写入权重相邻 test_results/。默认真实训练队列每个 seed 训练成功后，从本次训练日志唯一 [RUN] 路径读取本次实验目录，按 TopN manifest 首位（关闭则 best.pth）复测，等待退出后再启动下一 seed；无合格权重、测试失败均记为失败。QUEUE_TEST_ENABLED=0 可只运行训练及其内部评价，预检不会独立测试。独立复测仍为同12例，不是独立测试集。队列增加 flock 防止同一项目同一 CUDA_VISIBLE_DEVICES 标识重复队列；不同 GPU 标识可并行。锁不覆盖其他项目或手动任务，不识别索引和 UUID 指向同一物理 GPU 的别名。默认 QUEUE_LOCK_ROOT 为项目 logs/.seed_queue_locks。训练、TopN、网络及指标函数未修改。新增模拟测试覆盖独立测试阶段失败、重复队列拦截、手动测试日志。真实 GPU/数据仍未验收。

## 重复种子（最新）
允许 `RUN_MODE=train bash sh/run_seed_queue.sh synapse 2222 2222 3407 2222`，按输入顺序逐项独立训练和测试，不去重。每个任务在启动时获取秒级 YYYYMMDDHHMMSS 时间戳，使用 <时间戳>_seed_<种子>.train_log 引用对应独立训练日志，summary.tsv 使用 started_at 列，不再使用队列序号。训练权重和独立测试结果的末级目录同样使用秒级时间戳。正式训练无需额外等待，仅预检或模拟任务同秒时等下一秒；目录仍以 exist_ok=False 创建，不覆盖历史文件。单次 Shell 日志保留原有 mktemp 随机后缀以支持手动启动。不修改网络、训练参数、TopN、GPU 锁或串行等待。新增重复种子测试，验证每次测试使用对应训练目录。

2026-12-07：同卡队列锁已移除；同一队列仍按输入顺序串行，允许重复种子。默认 QUEUE_TEST_ENABLED=0，显式设1才自动独立复测。每个运行目录追加随机后缀防止并发冲突。
