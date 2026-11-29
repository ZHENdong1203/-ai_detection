# Multi-Agent + 消融实验 + 250 张人工标注接入说明

## 这次检查到的原项目
- `detection/multi_agent.py` 原来只抛出 `NotImplementedError`。
- `detection/ui.py` 原来显示 Multi-Agent 预留。
- Dataset A 当前代码全部作为开发集，Dataset B 为外部独立测试集。
- 人工标注存在 `data/detection/annotation_v2/{image_labels,visual_evidence,reasoning_reviews}.jsonl`（运行时目录，由 `benchmark.OUT` 决定）；**上传 ZIP 中没有这 250 张标注数据**，不会在代码包里虚构。

## 更新方式
1. 备份原项目及 `data`、`.env`，解压本 ZIP 到独立目录后比较合并。ZIP **故意不包含 `.env` 和任何真实数据**。
2. 推荐替换/增加 `detection/multi_agent.py`、`detection/multi_agent_experiment.py`、`detection/multi_agent_ui.py`、`detection/annotation_agent_analysis.py`、`detection/ui.py`。其他标注 UI 不修改。
3. `pip install -r requirements.txt`，再 `streamlit run app.py`。
4. 页面进入 AI 架构图检测 Benchmark → ⑥ Multi-Agent 与消融实验。先选 Dataset A、3 篇论文、GPT、image_only、full，运行并检查 `data/detection/runs/<实验ID>/predictions.jsonl`。
5. 使用不同实验 ID 分别运行 `full`、`no_visual`、`no_structure`、`no_semantic`、`no_validator`、`single_structured`。同一 ID 配置锁定，失败后可断点续跑。
6. 在页面选择已完成的 Baseline 和 Agent 实验，点击“生成 250 张人工标注关联分析”。CSV 输出到 `data/detection/annotation_agent_analysis/`。

## 250 张标注如何使用
- **第一阶段**：按 `task_id(image_id,seed=42)` 将图片级标注和 V1–V7 证据关联到各实验预测；对比相同图片在 Baseline 和 Agent 下的 FN/FP 变化，以及视觉证据类别分布。
- **第二阶段**：已完成的 Reasoning 核查可以作为典型案例和模型解释可靠性的补充分析，不强制完成全部 1000 条。
- **严格隔离**：人工标注、真实标签都不会输入到 Agent 的 API 提示词中；真实标签只在离线计算指标时使用。
- 由于 250 张是有目的抽样，不能把其视觉证据频率解释为整体数据集发生率。若它们曾用于 Agent 提示词开发，也不能再声称是独立测试样本。
- 关联 CSV 目前是**图片-实验行级**分析，并不自动断言 Agent 注意到了某一视觉证据。要证明证据利用改善，还应人工核对 agent_trace 中的具体证据。

## 方法与实验边界
- 这是**可运行接口的原型实现**，未实际调用外部 GPT/Qwen API，也未进行浏览器端到端测试。
- 5 角色为 3 个专家 + Evidence Validator + Decision。消融 `no_validator` 删除验证调用；`single_structured` 是较便宜的结构化单模型对照（仍有独立 Decision 调用），并非严格同 token 匹配。
- 正式实验应固定相同图片集合、模型版本、输入模式、提示词版本，并报告 AI Recall、Human FPR、Balanced Accuracy、Macro-F1、成本与延迟。不同实验可能出现失败样本，比较前应限制在共同成功图片上。
- Dataset B 应在模型及提示词冻结后运行，不要依据 Dataset B 的测试表现继续调参。
- `confidence` 是模型自报值，AUROC 仅作探索性参考。
- 本次打包不包含任何 API key、`.env`、原始图片或已完成的人工标注。
