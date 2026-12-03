# 验收状态
本提交为有限静态修复，不是科研级验收。远程文件已读取，未在用户服务器运行 Python、CUDA、训练、验证或测试。当前会话不能读取服务器真实数据或 GPU。前向、反向、权重重载、真实样本、图片保存、显存、训练效率均 NOT RUN / BLOCKED。没有正式训练命令获准执行。Synapse、ColonDB、ACDC 均不具备已验证的正式训练资格。

## 补充需求批次
GitHub 已提交安装脚本、训练入口和学习文档；本会话无法从本地容器直接克隆 GitHub（DNS 解析失败），尚未对本批次执行 bash -n、完整 Python 编译、依赖安装或训练。安装脚本内置 CUDA 测试尚未执行。真实数据、GPU、Synapse、ColonDB 验收继续 BLOCKED；不继承旧批次模拟脚本的 PASS 为本批次结果。

## 动态 TopN 本批次验收
本地 CPU PyTorch 2.10.0+cpu，实际运行 `python -m unittest discover -s tests -v`（仅本次新增的两份测试文件），4项全部 PASS。以下 Git Blob 与远程回读一致：utils/topn_selection.py 5cecf64bb1387848449fa3c29a25e08c54a2bcdc；utils/readonly_evaluation.py 6dfdc794ed0e64896a6a07611b294c3ce29f3cb3；tests/test_topn_selection.py c8951d436cbe668c5ceb5f4584bddc34d05025b3；tests/test_readonly_evaluation.py 78f81cb9a11654ada2f77030b836ebdff044bcec。检查动态入榜、淘汰、阈值、关闭时best、全测异常不保存、BN/Dropout eval、无梯度、状态摘要和故意 buffer 修改拒绝。容器 GitHub DNS 失败，未完整克隆和执行工程，Shell 未在真实 Conda 环境执行；真实 NIfTI 滑窗、GPU、Synapse 12例仍 NOT RUN / BLOCKED。

## 范围修正
上面原生 TopN 接入已撤销，不再适用于当前原生训练。之前的单元测试记录不代表本批次或真实 Synapse 验收。
