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

单次入口仍为 bash sh/start_train_synapse.sh；参数全部保持原有值，队列只覆盖 SEED。RUN_MODE 默认为 preflight，不能误将预检成功当训练完成。拒绝非整数、越界、重复种子及不存在的 launcher；仅支持 synapse，不为原生3D、ACDC及其他数据集扩展入口，不增加 TopN。每个真实训练进程仍由 train_synapse.py 负责独立初始化模型、优化器、调度器、seed 路径和 TopN；不修改训练/评价代码，不从上一种子继承权重。每个 seed 仍按现有18/12协议做训练内只读评价及入榜完整测试。当前没有独立 start_test_synapse.sh，队列不擅自新增测试或自动选择权重。

## 日志与状态
默认 logs/seed_queue_synapse_时间_随机串/ 下保存 queue.log、queue.pid、summary.tsv 和 exitcode；单次训练日志 logs/synapse_seed_种子_时间_随机串.log 及其 .pid/.exitcode 仍独立保存。模型路径原有 seed_目录不变。启动命令成功只表示已提交后台队列，查看最终 exitcode 才知道队列结果。summary.tsv 记录已完成、失败或取消的 seed，未启动者无记录；CONTINUE_ON_ERROR 默认为0。RUN_PURPOSE 仅写日志，不参与训练。不同队列可以并行，本脚本不实施跨队列 GPU 锁；请自行避免同一 GPU 重复提交。停止时确认 queue.pid 对应当前队列进程后发送 TERM，队列转发到活跃任务的独立进程组并停止后续任务，不全局杀进程。系统强制 SIGKILL 不保证正常记录退出状态。依赖 Linux Bash 和 util-linux setsid。

## 验收
使用本地模拟 Conda/Python 的 5 项集成测试验证串行、失败停止、失败继续、参数拒绝和 TERM 停止。未运行用户服务器实际 GPU、真实训练或数据。使用 python -m unittest discover -s tests -p test_seed_queue.py -v 可复验。两个 Shell 文件均经 bash -n 检查。
