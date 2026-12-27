# V8.2 Empirical Profile：独立外部实验（增量升级）

本补丁基于 `fullcode(7).zip`，不替换任何既有模型、运行配置、数据集清单、预测、评估结果或检查点。已有 V8.2 Full/Rubric-only、V8.1、Baseline 与消融实验的协议、模型哈希、默认运行 ID 算法、缓存签名及结果目录保持原样。新功能使用协议标识 `v82_external_empirical_fit_v1`，继续复用 V8.2 控制器和融合算法；不是对旧冻结模型直接换 Profile。

## 1. 安装与旧实验续跑

1. 当前 Dataset B 若还在运行，优先让它运行完毕。不要在 Streamlit 正在执行时替换源文件（可能触发重载）。
2. 备份项目，特别是 `.env`、`data/`、`frozen_160/`。退出 Streamlit 后，将增量 ZIP 中的文件按目录覆盖到原项目根目录（`D:\archdiagram_dataset`）。不要删除旧目录，不要使用空白项目替换现有 `data/`。完整代码包也仅含代码、原始归档清单和原版报告，不含本地运行数据；推荐使用增量包。
3. 按原方式启动。Dataset B 中选择原 `V8.2 · Rubric-only` 模型、原图片目录及原 `Full` 配置，点击“开始 / 继续独立测试”。同一冻结样本 ID、模型 SHA256、配置仍得到原 `b_v82_...` ID；已成功的模型/工具检查点继续复用。不得移动图片目录、修改标签、替换模型或删除缓存后期待相同签名。
4. 历史 `.jsonl`、`metrics.json`、`config.json`、`run_config.json`、`frozen_model.json`、`checkpoints/` 和 Baseline 数据无需迁移或重跑。

## 2. 新实证实验（建议在旧 B 测试完成后执行）

- 保留本地 `data/detection/dataset_a_split.jsonl`、原始图片、`data/detection/annotation_v2/image_labels.jsonl`、`visual_evidence.jsonl` 以及父模型引用的 `data/detection/sample_sets/set_...json`。原有 B `data/dataset_b/labels.jsonl` 及300张图片保持不变。A 的标注文件需采用原有任务编号，不需要再标注。
- 打开 `Dataset B 独立测试`，选择原来的 V8.2 Full 父模型（截图中的 GPT-4.1 image-only）。展开“新增：实证人工证据 Profile（独立开发拟合）”，确认不依据 B 表现选择证据或参数，点击“构建 / 继续实证 Profile 模型”。
- 系统用 B 的来源与真实文件哈希作隔离目标；对 A01/A02 已完成的开发标注进行筛选和去重。只统计双方共同记录为异常的维度，至少5张不同图片才设为优先维度。若无有效优先维度则明确拒绝创建等价模型，而不是伪造实证增强。
- 系统仅使用父模型准确对应的 A 冻结样本（通常160张），按新 Profile 重新收集必要的 Planner/Review 证据并拟合最终融合参数，符合模型及输入协议的父模型 A Direct VLM 结果自动复用。若父模型预测目录不存在，才重新调用 Direct VLM；若已有但校验失败则报错。不会将 B 参考标签交给训练，也不会输出或发布 A 的 OOF 性能（标注池与 A 拟合集允许重合，因为都是开发资料）。
- 模型保存在 `data/detection/v82_agent_runs/empfit_<hash>/frozen_model.json`，预先锁定的目标来源、父模型、Profile、A 来源均可审计。拟合中断可按相同配置继续。标注来源不全、文件缺失、目标来源重合或没有优先维度时不会伪造统计结果。
- 冻结完成后刷新页面（保持图片目录不变），选择标有 `Empirical Profile` 的新模型，选择 Full，点击原“开始 / 继续独立测试”。新 B ID 为 `b_v82emp_<hash>`，旧 B 的 `b_v82_...` 不变。B 只推理、不拟合；若原父模型同一 B 的 Direct VLM 已完整保存且匹配则自动复用，新的规划和复核需要 API 调用。首次运行时锁定 Baseline 来源，恢复时不自动换来源。
- 历史结果显示实际 Profile 模式、来源数量和优先维度；新 B 结果自动与预先指定父模型的同一 B 样本结果进行只读配对比较（若父模型结果尚未发布则等待其完成）。指标仍是专家参考标签一致性，并非真实绘制来源准确率。

## 3. 研究解释与限制

旧模型中的 `rubric_only`、`source_count=0` 与 `focused_dimensions=[]` 表示未使用实证统计；Full 不是实证 Profile 的同义词。A 内部标注和 A 拟合样本允许重合，但该训练过程不作为独立泛化结果报告；所有 A 拟合来源及 Profile 来源必须与 B 来源隔离。B 的目标承诺只包含 image_id、candidate_id、paper_id、image_sha256，不包含参考标签。此方案不能证明不存在不同哈希的语义近重复，也不能把单人专家参考标签变成真实来源标签。如 B 的既有结果已经影响新的实验方案，应报告为探索性实验，并考虑额外独立确认性数据。实际可用标注数及优先维度必须由用户本地的实际文件计算，不预设250张全部有效。

## 4. 本次文件范围

- `detection/external_empirical.py`（新增）：来源承诺、开发计划及父模型复用。
- `detection/v82_agent_experiment.py`：新增仅开发拟合分支；旧分支签名和结果不变。
- `detection/v82_fusion.py`：新增外部实证模型目标承诺校验，旧模型协议不变。
- `detection/dataset_b_test.py`：实证模型发现、独立 B ID、父 Baseline 复用及配对结果。
- `detection/dataset_b_ui.py`：新增实证拟合入口、实际 Profile 模式及配对对照。
- `test_external_empirical.py`：离线模拟和兼容性回归测试。
- 本指南及测试报告。

未修改 Baseline、原 V8.1/V8.2 提示词、工具、阈值、融合优化算法、冻结数据或历史实验目录。新增第二位 B 标注者及新版本标签的离线重评估不属于此次补丁；原 B 参考标签清单不变。
