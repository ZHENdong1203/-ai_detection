# Agent 与消融实验独立页面

在原有 AI 架构图检测 Benchmark 页面顶部增加三个切换入口：
- Benchmark 与人工标注：原有实验、盲标和错误分析
- Multi-Agent 检测：运行实验，按图片查看预测、Reasoning、Visual/Structure/Semantic/Validator/Decision 的输出
- Multi-Agent 消融实验：运行 full/no_visual/no_structure/no_semantic/no_validator/single_structured，比较共同样本的指标、调用成本和逐图输出

启动：`pip install -r requirements.txt`，然后 `streamlit run app.py`。

注意：运行结果保存在 `data/detection/runs/<实验ID>/predictions.jsonl`。若图片显示不可访问，请检查原数据的 `image_path` 是否仍指向本机有效路径。不要覆盖 `.env` 和 `data/` 下的人工标注。正式消融实验应使用相同的模型、输入模式、图片集合和抽样种子。不同运行配置必须使用不同实验 ID。

本次只进行了 Python 编译检查，尚未验证 Windows Streamlit 浏览器及实际 API 调用。
