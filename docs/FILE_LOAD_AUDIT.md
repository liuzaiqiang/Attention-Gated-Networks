# 文件加载日志
统一使用 utils/file_load_audit.py，成功消息仅在文件读取、解析及对应代码块内校验完成后输出；失败每次输出实际路径及异常并继续原有异常退出行为。不会为了记录而再次加载文件，不改变初始化、strict、map_location、weights_only、数据增强、指标或 TopN。
- FILE_LOAD_FOUND：仅路径存在性确认，绝非模型已加载。
- FILE_LOAD_OK：JSON 已解析、数据数组已读入、或权重已实际通过 load_state_dict 应用到模型；权重记录 strict、matched_keys、missing_keys、unexpected_keys、file_bytes、map_location。
- FILE_LOAD_PARTIAL：非严格加载返回缺失键或多余键，原有 strict=False 行为不改变；不能当成完整权重加载。
- FILE_LOAD_FAILED：缺失、格式/解析错误、数组校验或权重匹配失败，日志含 error_type/error（路径预检失败含 error）。不吞掉异常。
- FILE_LOAD_SKIPPED：新训练随机初始化，不使用预训练/恢复权重。Synapse 当前本来就不加载预训练权重；原生模型仍遵循原作者恢复/推理加载条件，不因日志改变。
每条带秒级带时区时间、kind、绝对路径、PID。现有 nohup 日志直接持久化，无另建重复日志。手动 Synapse 测试缺失权重以及原生训练缺失配置由后台 Python 报错，便于保存日志。
Synapse train.txt、test_vol.txt 校验后各记录一次；测试配置及 TopN/split manifest 解析后记录；训练 NPZ 首个成功样本跨 DataLoader worker/epoch 只提示一次，不代表全训练集已读完；H5 每个病例首次读入及校验成功提示一次，后续 epoch/入榜复测不重复。原生 NIfTI 首次图像/标签成功按 Dataset 实例共享标志，超声 HDF5 初始化与首样本也记录。预检仅检查存在性和非空，不冒称内容加载成功。文件失败即使先前读过仍记录。路径检查或脚本启动之前的其他错误仍由原有异常/标准错误记录。
本地使用与远程 Git Blob 一致的 helper 和测试文件实际运行 3/3 PASS，覆盖 JSON 解析成功去重和重复失败、共享首次标志、CPU PyTorch 完整/部分/失败权重加载。没有实际 GPU、真实医学数据或全部入口端到端验收；共享 flag 单测是同进程模拟，不宣称多 worker 实测。未扩展其他数据集。
