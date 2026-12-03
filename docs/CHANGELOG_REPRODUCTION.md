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

## 补充需求变更
增加共享权重路径解析至基类及分类器显式加载路径；完整 run checkpoint 保持在训练产物目录。原生 fresh train 接入超参数路径及单次启动保护。新增 RTX3090Ti 兼容环境安装脚本、固定依赖、原生后台训练入口、Synapse 协议说明、学习手册；核心 forward 的11条语句补充长注释，不改变其计算。全仓库逐行200字注释未完成。当前安装、GPU及真实数据验收均未执行。

## 动态 TopN 补充
新增动态候选排行、全体积滑窗评估、参数与 buffer 哈希只读保护、完整历史及可配置 Conda prefix。原生验证集排名，入榜候选才评价原生 test；测试指标不作为训练控制输入。无 Synapse 适配。空类规则和三维滑窗为明确新增的工程评价协议，非原论文原样复现。

## 用户最新范围修正（覆盖上面的原生 TopN 记录）
撤销原生3D/ACDC等非 Synapse 的 TopN、滑窗完整测试和相关 Shell/配置/路径参数。恢复原始周期保存；验证只读防护和 Conda prefix 保留。不扩展其他数据集。

## 多种子串行调度
参考 EMCAD run_seed_queue.sh，新建 Synapse 专用后台队列，复用单次启动器的 --queue-wait 模式，按种子独立日志、真实退出状态串行运行。未修改模型、训练、评价、TopN或其他数据集。5项模拟 Shell 集成测试通过；真实 GPU/数据未运行。

## 后台训练/测试统一
新增 Synapse 独立测试及 nohup 启动器、种子队列等待独立测试、GPU标识队列锁。只复用已存在的模型和评价代码，未改训练超参数、网络、TopN机制及其他数据集。真实 GPU/数据未验收。

## 允许连续重复种子
移除队列重复种子限制，日志引用按队列序号区分，summary.tsv 追加 queue_index。保持种子合法范围、GPU 锁、训练测试串行及核心科研代码不变。

## 重复种子时间戳简化
根据用户要求，任务日志引用和汇总改为启动时的秒级时间戳，取消队列序号，训练权重及独立测试结果目录由微秒改为秒。仅同秒极短任务等待下一秒；目录已存在则拒绝覆盖。其他机制不变。
