# 验收状态
本提交为有限静态修复，不是科研级验收。远程文件已读取，未在用户服务器运行 Python、CUDA、训练、验证或测试。当前会话不能读取服务器真实数据或 GPU。前向、反向、权重重载、真实样本、图片保存、显存、训练效率均 NOT RUN / BLOCKED。没有正式训练命令获准执行。Synapse、ColonDB、ACDC 均不具备已验证的正式训练资格。

## 补充需求批次
GitHub 已提交安装脚本、训练入口和学习文档；本会话无法从本地容器直接克隆 GitHub（DNS 解析失败），尚未对本批次执行 bash -n、完整 Python 编译、依赖安装或训练。安装脚本内置 CUDA 测试尚未执行。真实数据、GPU、Synapse、ColonDB 验收继续 BLOCKED；不继承旧批次模拟脚本的 PASS 为本批次结果。

## 动态 TopN 本批次验收
本地 CPU PyTorch 2.10.0+cpu，实际运行 `python -m unittest discover -s tests -v`（仅本次新增的两份测试文件），4项全部 PASS。以下 Git Blob 与远程回读一致：utils/topn_selection.py 5cecf64bb1387848449fa3c29a25e08c54a2bcdc；utils/readonly_evaluation.py 6dfdc794ed0e64896a6a07611b294c3ce29f3cb3；tests/test_topn_selection.py c8951d436cbe668c5ceb5f4584bddc34d05025b3；tests/test_readonly_evaluation.py 78f81cb9a11654ada2f77030b836ebdff044bcec。检查动态入榜、淘汰、阈值、关闭时best、全测异常不保存、BN/Dropout eval、无梯度、状态摘要和故意 buffer 修改拒绝。容器 GitHub DNS 失败，未完整克隆和执行工程，Shell 未在真实 Conda 环境执行；真实 NIfTI 滑窗、GPU、Synapse 12例仍 NOT RUN / BLOCKED。

## 范围修正
上面原生 TopN 接入已撤销，不再适用于当前原生训练。之前的单元测试记录不代表本批次或真实 Synapse 验收。

## Synapse 训练+独立测试队列统一验收
本地执行 bash -n 检查 sh/run_seed_queue.sh、sh/start_train_synapse.sh、sh/start_test_synapse.sh，通过；执行 python -m unittest discover -s tests -p test_seed_queue.py -v，8/8 PASS（模拟 Conda/Python），覆盖严格训练→测试→下一 seed、训练失败停止/继续、独立测试失败停止、同 GPU 标识队列锁、手动测试 PID/日志/退出状态、非法输入、TERM 取消。四份文件 Git Blob 与待提交树一致：run_seed_queue.sh 53069b4c206ffd988666c9fe6bf276e20edca750；start_train_synapse.sh 38e7443a2080201fac93daf16373d22ca58a5919；start_test_synapse.sh 9288f221e9b2807b80e164891095605f5c47450b；test_seed_queue.py 9c6f55cfdf9f8161ce28a03bf2fb1af252dc7a61。真实 test_synapse.py GPU 推理、实际 Conda 安装、真实数据与训练均未运行；不能将 Shell 验收等同模型指标验收。网络、训练入口、评价和 TopN 文件未改动。

## 元数据工具验收
本地 python -m unittest discover -s tests -v（仅元数据测试文件）1/1 PASS；PyTorch 2.10.0+cpu 小型 Conv2d/SGD/StepLR 元数据 JSON 与 torch RNG 不变检查 PASS。与远程 Git Blob 一致：utils/run_metadata.py 0b01c3e7791a72907fd83906a2f2017c15f67e62；tests/test_run_metadata.py 3764c5f38868320c7bc6c18152877b70d4da2cf8。未实际运行修改后的完整训练/测试入口或 GPU，未运行全部集成测试。

## 文件加载审计工具
本地 `python -m unittest discover -s tests -v`（仅 test_file_load_audit.py）3/3 PASS，实际 CPU PyTorch Linear state_dict 完整加载、非严格缺键、严格失败和文件缺失验证；JSON 重复成功/失败及首次样本标志验证。helper 与测试 Git Blob 分别为 a88f076db18f3b1386fb16d77c9b1d38b9015582、e6e42805b3416de3123aa3005972f7e7d52，与远程待提交树一致。未执行真实 GPU、真实文件及多 worker 集成测试。

## 2026-12-07 更新
本批次远程提交与回读已完成；未执行更新后的 Python / Shell、真实数据、GPU、PNG、复杂度测量。新增有限步 smoke_synapse.py，使用真实训练两批、模拟前后向、严格重载及首个评价病例的单切片接口；不构成完整测试或正式训练验收。

### 本批次实际局部 CPU 验证（2026-12-07）
在容器临时目录复原远程三份文件并以 git hash-object 核对：utils/topn_selection.py=b34c8e9fc41c15ab424430d4e046ad4ff8d264cc；tests/test_topn_selection.py=6d56f363cf827af2dbc18d70fb816b1c490e14e9；utils/synapse_surface.py=6215b28910ac49a1e222957f0064b574b2ec7cfc。`python -m unittest discover -s tests -v`（仅上述 TopN 测试）2/2 PASS，覆盖阈值、动态榜单、同分、八器官命名、禁用和完整评价异常。50对三维随机掩膜（含远离真值的假阳性）×2种 spacing，裁剪表面 HD95/ASSD 与原全网格算法 np.testing.assert_allclose(rtol=0,atol=1e-12) 100/100 PASS。该结果不代表完整模型、Shell、真实 Synapse 数据、GPU、绘图或环境安装通过。其余验收继续 NOT RUN/BLOCKED。
