# A01 / A02 人工标注一致性页面

进入 **AI 图检测 Benchmark → 检测模块 → 人工标注一致性**。

## 数据及范围
- 自动读取 `data/detection/annotation_v2/image_labels.jsonl` 和 `visual_evidence.jsonl`。
- 存在 `data/detection/four_baseline_analysis/annotation_samples.csv` 时默认使用该清单，亦可上传原始标注清单（image_id 或 task_id），或选择全部历史任务。
- 按 task_id / reviewer 去重并按最新有效状态确定是否完成；只统计 A01/A02。双人共同完成才进入配对统计。实际样本数量不自动截断为 250。
- 该页面独立于冻结 160 张实验样本、不调用模型、不写入或修改标注。

## 指标
- 来源：三个类别 Human/AI/Unsure 的原始一致率与 Cohen κ；另提供两名标注者均明确给出 Human/AI 的二分类结果和独立分母。
- 异常：主指标为 Yes/No 配对（排除 Uncertain/缺失），三分类热力图保留 Uncertain。
- 置信度：1–5 主观评分，展示均值及双人评分均有效的分布。
- V1–V7：对双方至少各有一条有效视觉证据记录的共同任务，按图、维度去重异常正例；Jaccard = 双方均记录 / 至少一方记录。没有正例时指标不可定义；记录状态一致率和 κ 只描述记录行为，不证明未记录的异常不存在。
- 图表工具栏可导出 SVG；报告 ZIP 包含逐图配对、指标、证据统计和矩阵 CSV，以及完整 JSON。

## 替换方式
保留现有 data、runs、.venv、.env 等本地文件。只需要替换/添加以下 3 个运行时代码文件：
- detection/ui.py
- detection/annotation_agreement_report.py
- detection/annotation_agreement_ui.py

依赖沿用上一版（Streamlit >= 1.52、Plotly、Pandas）。新增 test_annotation_agreement_report.py 可执行 `python -m unittest -v test_annotation_agreement_report`。

本次基于上一轮修复版 ZIP，使用模拟数据完成实际 Streamlit 页面、六张图表、分歧筛选、缺失数据提示和 CSV/JSON 导出测试；未提供用户本地真实人工标注文件，因此不填报任何实际一致率。
