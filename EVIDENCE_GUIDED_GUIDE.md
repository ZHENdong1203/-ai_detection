# 人工证据驱动 Multi-Agent 使用说明

## 新增文件
- `detection/evidence_profile.py`: 读取第一阶段人工视觉证据，按开发集允许的 image_id 生成可追溯 Profile。
- `detection/evidence_analysis_ui.py`: 人工证据分析独立页面。
- `detection/multi_agent.py`: 可选 Evidence Profile 指导 Visual/Structure/Semantic 的检查清单。
- `detection/multi_agent_experiment.py`: 实验配置锁定 Profile 版本及内容哈希。
- `detection/agent_pages.py`: Agent/消融页面选择 Profile，并在对比表显示 Profile。
- `detection/ui.py`: 增加“人工证据分析”入口。

## 操作
1. 保留本地 `.env`、`data/` 和 250 张人工标注；解压项目代码并合并。
2. `pip install -r requirements.txt`；`streamlit run app.py`。
3. Benchmark > 人工证据分析：从匹配的标注图片中**明确选择允许用于开发**的 ID，输入新 Profile 版本并生成。默认不选任何图片。
4. Multi-Agent 页面选择 Profile 或“不启用”，固定同一模型、输入模式、图片集合与随机种子分别运行，使用不同 run ID。
5. 消融页面对比 `full`、`no_visual`、`no_structure`、`no_semantic`、`no_validator`，以及有/无 Profile 的 `full`；只比较共同 image_id。

## 重要限制
- 目前统计的是 **每个维度出现至少一条 anomaly 证据的图片比例**，并不是 AI 生成图总体异常率。未记录证据不等于没有异常。
- 当前版本没有实现按 FN/FP 自动学习权重；不会在推理时读取图片的人工标签或 Ground Truth。
- 若标注图片被用于方法开发，则它们不能作为独立最终测试集；Dataset B 必须在冻结方法后测试。
- `profile_version` 对应的文件创建后禁止覆盖；修改选择需新建版本。
- 同一 run ID 的实验配置包含 Profile 内容哈希，不能静默换 Profile 续跑。
- 目前没有真实 API 端到端测试，先用 2–3 张开发图片验证。
