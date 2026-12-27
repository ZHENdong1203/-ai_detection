# Dataset B 独立测试（300 张专家复审图）

## 直接使用已经生成的清单（推荐）

将此增量包解压覆盖到之前的项目根目录，保留原有 data、.env、.venv 及实验目录。
本次已根据 expert_reviews_v5.csv、candidates.jsonl、papers.jsonl、original_figure_reviews.jsonl 生成：

```text
项目根目录/
  data/
    dataset_b/
      labels.jsonl                # 300 条参考标签、图名、paper_id、candidate_id、caption、context
      source_mapping.csv          # 复审编号与原始图片来源的关联，可按此复制图片
      source_audit.json           # 关联统计
      expert_reviews_v5.csv       # 原始专家复审备份；不作为 Agent 输入
      images/                     # 建议放全部300张实际 PNG（本包无图像字节）
    detection/
      v81_agent_runs/             # 保留已有 A 冻结模型
      v82_agent_runs/
      runs/                      # 保存 A 和 B 的独立运行结果
      sample_sets/               # 启动 B 后生成 B 的实际图像哈希清单
```

图片原文件名不改，例如：
`data/dataset_b/images/c91f2bee8c9c9e75_f6_p14.png`。
也可以不复制图片，直接在独立测试页面把“图片目录”设置为原 2024–2025 年项目的 candidates 文件夹，例如 `D:/your_project/data/candidates`。
文件必须为原标注图，不能用重裁剪/缩放替代。按 `source_mapping.csv` 精确匹配，缺图会阻止启动，绝不静默删样本。

## 原始数据放置方式（可选，仅在需要重新构建时）

若要重建清单，将以下文件放到 `data/dataset_b/raw/`：
- expert_reviews_v5.csv
- candidates.jsonl
- papers.jsonl
- original_figure_reviews.jsonl
- architecture_screening.jsonl（可存档，本次构建使用已通过人工初审的候选图，不需要它）

运行 `python -m detection.dataset_b --raw-dir data/dataset_b/raw`。
如果已有不同的清单，程序会拒绝覆盖，请通过 `--output-dir` 另建目录并确认来源。已生成的原始清单无需重建。

## 本次来源核对结果

- 300 个唯一复审编号均通过 SHA256(candidate_id) 的前16个十六进制字符精确匹配。
- 300 个候选图最近一次初审均为通过；300 个文件名唯一。
- 257 篇来源论文；2024 年 237 张，2025 年 63 张；ICLR 250 张，ICML 50 张。
- 967 条论文记录中有4条重复论文编号，来源标识一致，取最新记录。
- 专家参考标签：是（疑似 AI 生成或编辑）141，否159。其中299条完整、1条待补充（否，只有来源判断，缺置信度/证据）。保留全部300条二分类参考标签，并非补造标注内容。
- 300 条 caption、method_context 均非空；context 原样来自候选记录（统一换行），并非重新核实的正文定位；上下文测试需选和 A 一致的输入协议。
- 已核对与归档的 A 160 张清单 image_id/candidate_id/paper_id 无重叠。但本地实际图片字节尚未提供，SHA256 与实际模型 Profile 的隔离由运行程序再次核验。专家参考标签不是经过原始绘制过程验证的真值。

## 运行

1. `streamlit run app.py`，进入 AI 图检测 Benchmark → 检测模块 → Dataset B 独立测试。
2. 填图片目录，确认300/300。
3. 选择在 Dataset A 已冻结、预先确定的 V8.1 或 V8.2 模型及其已训练的 Full/关闭人工证据配置。模型 provider、ID、输入模式、版本及特征协议必须与冻结模型相符；请保持原 .env 配置。
4. 确认 B 不用于选模或调参，再点击开始/继续。一次运行同时产生 Direct VLM、V7 Anchor 和所选 Agent。自动 ID 绑定测试清单及冻结模型，重复点击使用同一阶段缓存，不重训 B。
5. 完成后独立页面可查看指标、混淆矩阵、与 Direct VLM 的配对变化、导出 CSV/JSONL。结果记录不混入原 A 160 张列表。

注意：缺少冻结模型时，必须先在 A 完成对应 Agent 运行；不能在 B 临时拟合模型。不要删除原有 A 模型、缓存或结果。以作者实际确认的抽样与标注口径报告论文结果。

## 修改文件
- detection/ui.py（新增入口）
- detection/dataset_b.py（精确关联、清单、图片校验和冻结）
- detection/dataset_b_test.py（冻结模型选择、B 独立推理和结果读取）
- detection/dataset_b_ui.py（独立测试页面）
- test_dataset_b.py（离线回归与模拟 Agent 测试）
- data/dataset_b/（实际生成的清单和专家 CSV）

本次验证了真实300条元数据、模拟图像的冻结、模拟 V8.2 A→B 全流程、原有实验回归和 Streamlit 缺图状态。实际300张图片及模型 API 未调用。
