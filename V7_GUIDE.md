# V7 · Tool-Augmented Quantitative Evidence Fusion（双输入模式）

## 1. 推荐先看运行结果（已经复现）

本包在原版 `fullcode_shared_sample_evaluation.zip` 基础上直接升级原 Multi-Agent 检测模块（无独立 V7 页面），原来的图片采集、生成、Benchmark、固定样本集、Baseline、V4/V5/V6、旧消融页面仍保留。

**以下已复现的指标仅来自 Image Only。Caption-Context 本版已恢复，尚无真实 Caption-Context 运行结果。** Image Only 测试结果在 reports/gpt_development 与 reports/qwen_development。 它们来自用户提供的 runs_set_2535d5acf5bef31d472f2daa172b75f195ba82230af233c95cc1b6510a531642.zip，160 张完全相同的记录（Human 80 / AI 80；76 个论文分组）。GPT V6 的 161 条 JSONL 按唯一 Image ID 去重，保留最近成功记录；配对时检查图片 ID、SHA256、配置、标签、候选图和来源。由于原始图片未上传，这次只匹配了**日志记录的** SHA256，不是重新计算原图字节的哈希。

| 模型 / 方法 | Accuracy | Macro F1 | AI Recall | Human FPR | AUROC（全部分数） |
|---|---:|---:|---:|---:|---:|
| GPT Baseline | 53.750% | 0.4280 | 10.00% | 2.50% | 0.6984 |
| GPT V6 | 18.750% | 0.2539 | 10.00% | 10.00% | 0.4663 |
| GPT 仅分数校准 | 63.125% | 0.6053 | 37.50% | 11.25% | 0.6957 |
| OpenCV Only | 58.750% | 0.5833 | 48.75% | 31.25% | 0.6322 |
| **GPT V7** | **65.625%** | **0.6446** | **47.50%** | **16.25%** | **0.7159** |
| Qwen Baseline | 50.000% | 0.3543 | 2.50% | 2.50% | 0.4939 |
| Qwen V6 | 49.375% | 0.4818 | 28.75% | 26.25% | 0.5104 |
| Qwen 仅分数校准 | 48.125% | 0.4367 | 76.25% | 80.00% | 0.4727 |
| **Qwen V7** | **58.125%** | **0.5775** | **48.75%** | **32.50%** | **0.6212** |

V7 覆盖率 100%（本次现有日志均有效）；V6 拒判不计为正确。GPT V7 正确识别 105/160，Baseline 86/160：纠正 30 张、退化 11 张，净增 19 张。逐图 McNemar p≈0.004324；按 paper/source/hash 连通组 bootstrap 的准确率差 95% 区间约 [4.82,18.71] 个百分点。Qwen 净增 13 张但逐图 p≈0.1360，且工具单独使用的 Accuracy 略高于 Qwen V7。GPT V7 vs 仅分数校准：+2.5pp，逐图 p≈0.6358，分组 bootstrap 区间跨零。逐图检验没有考虑同论文图片相关性；bootstrap 基于本组 OOF 预测，是探索性估计而非独立实验的确证。

**重要：** 所有数字均为 Dataset A 开发集分组五折 OOF；未在测试折拟合缺失值、标准化、权重或阈值。设计是在看过本批历史结果后进行的，仍存在研究设计的事后选择风险。独立 Dataset B 未提供，因此不能对泛化、工具净贡献、Agent 自主规划作已证实的结论。29/80 Human 标签为 proxy_unverified，需人工核验；其余 51 标为 high_confidence_human。

## 2. V7 架构

```text
原始架构图
 ├─ 相同输入模式的 VLM Baseline（一次调用，或复用已验证分数）
 │   └─ AI directional score = confidence (AI) / 1-confidence (Human)
 └─ 本地量化视觉工具（默认与历史 flat_fill_v2 完全一致）
     ├─ eligible_fill_ratio
     ├─ log1p(candidate_pixel_ratio × 1e6)
     ├─ log1p(candidates_per_megapixel_fill)
     ├─ flat_fill_residual_mean
     └─ flat_fill_residual_p95
              ↓
 Median imputation + StandardScaler
              ↓
 Logistic Regression (C=1, class_weight=balanced)
              ↓
 固定阈值 0.5 → Human / AI + score + 证据贡献
```

- 固定种子 42、五折 StratifiedGroupKFold；以 Paper ID / Candidate ID / 图片 SHA256 的连通组隔离。
- 同一折内仅训练部分参与 imputation、scale、拟合，测试部分只推理。
- V7 特征白名单明确排除宽高、绝对像素/噪点数、文件路径、生成器、Prompt 模式、真实标签、V6 决策分数和自然语言证据。
- AI/Human 二分类，不为不确定性制造拒判；分数并不是经过验证的概率。若上游失败，显式中止并要求完成既有 Baseline，绝不静默过滤样本。
- V7 的证据融合不是传统多角色辩论。保留真正有用的连续数值，模型参数可导出 JSON；不使用 pickle。单图返回标准化 logit 特征贡献（不是因果证据）。
- 新增可选 `normalized_768_multitool_v1`：归一到 768×768 lossless PNG，加入边缘密度、频域高频比例、局部 tile 边缘 P90。它独立训练/独立测试，不允许与 native 特征模型混用。此新分支尚无原图验证结果。归一化会改变几何和高频信息，不能直接替代原始版本；且原 Baseline 仍使用原图，因此这是**工具侧**控制实验，不是全输入受控实验。若论文研究图像来源的内在迹象，后续还要统一 VLM 输入及采集压缩流程重新建立 Baseline。
- 当前优化刻意不增加五角色调用或声称 LLM 自主工具规划已带来提升。固定、可复现的定量融合才是已验证的 V7 核心。OCR / 自主规划可在有独立证据时新增。

## 3. 安装、直接重新运行 Agent（推荐）

保留你现有的 `data/`、`.env`、原始运行日志，将压缩包代码解压覆盖到原项目（建议先备份旧代码，不删除数据）。本包不含原始数据或 API 密钥。

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

1. 进入原来的「AI 图检测 Benchmark → 统一实验样本集」，激活原来相同的固定样本（推荐 Human 80 / AI 80）。
2. 进入原来的 **Multi-Agent 检测**，在架构中选择 V7（当前默认 V8，历史 V6/V5/V4 仍可切换）。选择 GPT 或 Qwen，然后在原「输入模式」选择 **Image Only** 或 **Image + Caption + Context（Caption-Context）**。选择原始图像 flat_fill_v2（Image Only 已验证的核心特征）。两种输入模式都运行 V7，不需要切换旧 Agent。
3. 点击「开始 / 继续运行」。**无需额外运行 Baseline、无需手动配置融合模型、无需进入独立 V7 页面。**
4. 默认直接逐图请求当前配置的 VLM，并计算 OpenCV 数值特征。一张图正常一次模型请求（失败重试可能更多），全样本证据收齐后自动进行按论文/候选图/图片哈希分组的 5 折 OOF。模型训练和每个测试折严格隔离；程序同时保存本次原始 VLM Baseline 与所有融合/消融统计。
5. 原 Agent 结果页自动显示 V7 的预测、Global VLM、OpenCV 特征和贡献、同次 Baseline 对比及消融统计。可选择先前保存的 Baseline 作补充对照，但严格比较建议使用同次 VLM 输出。
6. 断电、失败、工具异常时保留已经成功的 VLM 半阶段及工具半阶段，用相同实验 ID 续跑。若证据未收齐，不会生成一个只对成功子集训练/评价的 V7 结果。使用**新实验 ID**才能从头运行。

建议 GPT 优先，确认 `DETECT_GPT_MODEL=gpt-4.1` 与上一轮模型一致；Qwen 原日志模型是 qwen3-vl-plus，如需复现应配置同一模型。上游 Prompt 原样保留。

在「调用与复用设置」中，可选择历史 Baseline（必须完整、同样本集、同模型、同输入模式、同 Prompt、SHA256 及来源一致。Caption-Context 模式还严格匹配 Caption/Context 原文）。此模式重新运行 OpenCV，但不请求 VLM，适于精确复核上轮结果。默认是重新调用 VLM，因此**新结果可能不同于附带的历史 65.625% / 58.125%**。

### 两种输入模式及结果隔离

| 输入模式 | 实际发送给 VLM 的内容 | OpenCV 工具 |
|---|---|---|
| Image Only（image_only） | 图片，不发送 Caption / Context | 原图 |
| Image + Caption + Context（context_aware） | 图片 + 原 Caption + 原 Context（沿用 Baseline 原有截断规则） | 原图 |

V7 分类器依然只使用 VLM 的连续分数与量化视觉特征；文本本身不作为额外分类器特征。真实标签、生成模型名称、来源 ID 不进入 VLM。缺少的 Caption/Context 使用空串，页面显示缺失数量。两种模式必须分别运行各自 Baseline 和融合参数，互相禁止复用、续跑或交叉作为 B 冻结模型。Image Only 保留上版默认实验 ID 格式，Caption-Context 使用不同默认实验 ID；配置与特征包也记录 input_mode，Context 行另记输入文本哈希。

### 消融实验
进入原来的 Multi-Agent 消融实验，保持 V7：
- Full V7：VLM score + 量化视觉工具。
- 仅 VLM 分数校准：删除量化工具特征，只利用原始 VLM 连续分数。
- 仅视觉工具：删除 VLM 特征，只利用量化特征。
- Raw Baseline 在同次运行自动输出为普通 Baseline。

批量运行只做一份 VLM 与本地 OpenCV 采集，三个消融与原始 Baseline 共用。单项工具消融的逻辑推理 API 成本为零，但共享采集阶段仍产生一次 VLM 请求（如选历史 Baseline 则为零）；记录新调用数和单方案逻辑调用数的区别。

## 4. 后续独立 Dataset B（不额外创建页面）

在 Dataset A 完成实验后，系统自动生成 `data/detection/v7_agent_runs/<run_id>/frozen_model.json`。冻结 A 的方法/特征版本/模型及阈值后再激活 B，并进入原 Multi-Agent 检测页面。选择相同 provider/模型/输入模式/工具方案，选择系统列出的不重叠 A 模型，开始运行。**B 不训练、不交叉验证、不选择阈值**，会验证 A/B 的图片 ID、实际哈希、Paper ID、Candidate ID 不重叠。作者仍需核实标签来源及语义近重复，确保 B 未用于选方案。

A 训练来源必须是真实验证过冻结图片字节的实验。历史日志附带的模型只有记录哈希，不能作为严格 B 的训练模型。直接重跑 A 即自动得到实际验证的模型。

## 5. 可选命令行（与原页面相同后端）

无需先跑 Baseline。默认使用当前已激活的统一样本集，也可加 `--sample-set-id`。

```powershell
python -m detection.v7_agent_experiment --provider gpt --input-mode image_only --run-id agent_v7_gpt_001
python -m detection.v7_agent_experiment --provider gpt --input-mode context_aware --run-id agent_v7_gpt_context_001
python -m detection.v7_agent_experiment --provider gpt --input-mode context_aware --run-id ablation_v7_gpt_context_001 --batch
```

严格 B：

```powershell
python -m detection.v7_agent_experiment --provider gpt --input-mode image_only --run-id agent_v7_gpt_B001 --frozen-model "data/detection/v7_agent_runs/agent_v7_gpt_001/frozen_model.json"
```

如只想复现旧 ZIP 中的历史结果（并非正常 Agent 跑法）：

```powershell
python -m pip install -r requirements-v7-replay.txt
python reproduce_v7.py --zip "D:\your\runs_set_2535d5acf5bef31d472f2daa172b75f195ba82230af233c95cc1b6510a531642.zip" --out reports/reproduced
```

## 6. 目录及输出

```text
data/detection/
  runs/
    <run_id>/                     # Full V7 Agent，原有结果格式
      config.json
      predictions.jsonl
      metrics.json
      errors.csv
    <run_id>_baseline/            # 同次原始 VLM Baseline
    <run_id>_score_calibration/   # 批量或选中此消融时保存
    <run_id>_tool_only/           # 批量或选中此消融时保存
  v7_agent_runs/
    <run_id>/
      run_config.json             # 锁定样本、模型、schema、评分来源
      vlm/                        # 每图成功 VLM 缓存与校验
      tools/                      # 每图成功工具缓存与校验
      status.json                 # 续跑与失败状态
      bundle.json                 # 量化特征及来源审计
      report.json                 # 全部方案、配对比较、五折审计
      metrics.csv
      paired_predictions.csv
      frozen_model.json           # A 自动保存，用于独立 B；B 不生成新模型
```

## 7. 测试与限制

```powershell
python -m unittest test_v7 test_v7_agent_integration -v
python -m unittest discover -v
```

实际测试通过的 9 项集成测试包括：原 Agent 入口自动 OOF/保存 Baseline、三组消融共享一次采集、失败断点续跑、历史 Baseline 复用、B 不训练且拒绝来源重叠、冻结样本/实验配置冲突拒绝，以及双输入模式的完整采集、历史文本验证、缓存和冻结模型隔离。另 11 项 V7 测试和 11 项可执行旧回归测试通过。真实历史运行 ZIP 已重新验证。集成测试使用真实合成图片文件/哈希及 Mock VLM 和 OpenCV 提取器；未实测真实 API、真实原图和 Streamlit 页面交互，因环境缺少源图片与部分运行依赖。上一轮历史指标不可作为本次重新调用模型的保证。
