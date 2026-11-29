# 自动人工证据分析（本次修改）

启动：`streamlit run app.py`，进入 **AI 架构图检测 Benchmark → 人工证据分析**。

- 自动从 `data/detection/annotation_v2/image_labels.jsonl`、`visual_evidence.jsonl` 读取最新记录，并按 task_id 关联 Dataset A；无需逐张选择。
- 统计 V1–V7 在 AI/Human 中的异常图片数与组内比例。只计 `evidence_type=anomaly`，每张图片每维度只计一次。
- 自动扫描 `data/detection/runs/*/predictions.jsonl`，提供 Baseline 选择、TP/FN/FP/TN 关联表、组内比例、逐图明细和 CSV 下载。
- Profile 只使用 `dataset_a_split.jsonl` 中 `split=dev/development/train` 的已标注图片，非开发集自动排除；版本已存在时拒绝覆盖。
- 所有分析仅为离线诊断，不能把标注结果作为逐图 Agent 推理输入。250 张属于目的性样本，不能推断总体发生率。

## 注意

本 ZIP 为代码完整包，不包含你本地的 `.env`、原始图片、模型权重、人工标注和运行结果。升级前备份这些文件；将本地 `data/` 目录保留在新项目根目录。若提示缺少数据，请先在 Benchmark 中构建 Dataset A，并检查文件目录。
