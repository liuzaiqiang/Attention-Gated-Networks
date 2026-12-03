# 本次有限变更
- train_segmentation.py: 移除训练中 test 数据读取与逐轮评价。
- models/feedforward_seg_model.py: no_grad、argmax、标量 loss.item、严格加载显式完整权重。未改 AG 网络结构或原损失。
- validation.py: 要求推理配置与明确 checkpoint，阻止随机初始化被当成已训练模型。
- utils/util.py: JSON 文件上下文关闭。
- dataio/loader/utils.py: nibabel 新 API，保留原数组类型转换。
- utils/error_logger.py: np.float 改 float。
- project_paths.py、dataio/loader/__init__.py 和六个 JSON: 共享数据根解析，保留显式绝对路径覆盖。
未在本地或服务器运行这些修改后的完整工程；未生成任何实验结果。未修改 EMCAD。未完成全部逐行注释和七个启动脚本。

## 后台启动
sh/prepare_native_ct.sh 改为 nohup 后台运行，独立日志、PID、退出码均写入 logs/。本地 bash -n 和模拟解释器成功/失败退出码检查通过；非真实数据或 GPU 测试。当前分支只有此一个 Shell 文件。
