# V8 自适应证据驱动视觉智能体

**Adaptive Evidence-Driven Visual Agent (V8)**

在 V7 量化证据融合基础上增加真实模型规划、白名单工具调用、证据状态、按需反思和有限循环。旧版本（V4/V5/V6/V7）、数据采集、生成、人工标注、Caption-Context 回填、统一冻结样本集均保留。未新增独立页面：进入原 Multi-Agent 检测 / Multi-Agent 消融实验即可选择 V8（默认）。

## 1. 安装与运行

将 ZIP 内容覆盖到原项目目录，务必保留原来的 `data/`、`.env`、图片、PDF 和历史运行记录。

```shell
python -m pip install -r requirements.txt
streamlit run app.py
```

原模型配置不变（DETECT_GPT_MODEL / DETECT_QWEN_MODEL 和对应 API KEY/BASE URL）。
统一实验样本集使用已经激活的冻结清单。若需恢复历史 160 张，按 CAPTION_CONTEXT_GUIDE.md 操作；原历史清单包含 160 条 Caption，156 条 Context，另 4 条需要本地 PDF 读取后补齐。代码不含实际原图或 PDF，不重新抽样。

### 原有页面

- **Multi-Agent 检测**：V8 为默认架构，选择 GPT/Qwen、Image Only 或 Caption-Context；选用同一冻结清单的历史 Baseline 或重新调用。实验完成自动保存原始 Baseline、V7 对照及 V8 Full。
- **Multi-Agent 消融实验**：同样选择 V8，默认五组运行（一键批量自动包含 Baseline）。同一批次共享原图评分、基础视觉证据和可共享的规划/工具缓存。各路径只观察自己允许执行的证据。
- **逐图检查**：可查看初步模型评分、Planning Agent 的真实输出、实际工具路径与测量值、Reflection Agent 动作、V7 anchor 及有界 logit 修正。
- **结果报告**：Accuracy、Macro-F1、Recall、FPR、AUROC、覆盖率、每组成本、动态工具路径、配对增减错误、McNemar 和论文分组 bootstrap。保存完整 JSON/CSV。

### CLI

```shell
# 当前激活样本集；V8 Full + V7 + 同次 Baseline
python -m detection.v8_agent_experiment --provider gpt --input-mode image_only --run-id v8_gpt_image

# 批量消融：原始 Baseline + 五个融合/Agent 组
python -m detection.v8_agent_experiment --provider gpt --input-mode image_only --run-id v8_gpt_ablation --batch

# Image + Caption + Context
python -m detection.v8_agent_experiment --provider qwen --input-mode context_aware --run-id v8_qwen_context --batch

# 复用原始评分（必须匹配模型、Prompt、输入模式与固定图像）
python -m detection.v8_agent_experiment --provider gpt --input-mode image_only --run-id v8_gpt_reuse --batch --baseline-path data/detection/runs/gpt_image_only_your_run

# 独立 Dataset B：先激活 B 样本集，再选取 A 上冻结的相同配置模型
python -m detection.v8_agent_experiment --provider gpt --input-mode image_only --run-id v8_b --batch --frozen-model data/detection/v8_agent_runs/v8_gpt_ablation/frozen_model.json
```

同一个实验 ID 必须保持原选项、消融组、模型、输入模式、冻结清单、来源和协议一致。失败后用完全相同的 ID 断点续跑。切换配置请使用新 ID。切勿同时从多个进程运行同一实验 ID。历史 Image Only 如发生经 SHA256 校验的纯文本/路径迁移，也可在 V8 复用历史 Baseline；Caption-Context 仅允许同一冻结清单、相同原文配置。

## 2. Agent 不是固定角色链

1. **Perception**：保留原来的 direct_vlm_v1 视觉检测作为标准初始评分，避免改变 Baseline Prompt 后混淆比较。采集原始 V7 的 5 个量化特征（默认 native_flat_fill_v2）。
2. **Planning Agent**：调用同一 GPT/Qwen 模型，使用初始预测/理由、量化证据以及模式允许的 Caption/Context，返回零到两个可选工具、是否需要反思及原因。文本型规划请求不需要重复上传图像。不是预设 if/else 选工具。
3. **Tool execution**：程序校验工具名称、动作和预算后真正执行选中的本地像素操作。可选工具为 color（平坦区域/残差）、texture（频域/局部纹理）、structure（Sobel 方向/长连续边缘）。核心仍使用 V7 OpenCV；追加工具使用 Pillow/NumPy/SciPy，保留原图比例并标准化长边。图文语义由感知和反思模型处理（没有单独增加 OCR/语义工具）。工具输出是客观测量，不是 AI 生成标签。
4. **Reflection Agent**：初始 AI Score 距 0.5 不超过 0.20，或者规划智能体要求复核时，模型看到原图和已经采集的证据，返回 finish 或 inspect 动作、0–1 主观评分与证据理由。inspect 仅允许未执行的工具，且总数不超过 2；再反思一轮必须终止。没有利用真实标签来触发复核，也没有把反思分数直接设成最终标签。
5. **Anchored fusion**：V7 精确作为锚点。追加工具的数值字段和可用性掩码、最终反思评分可以修正核心 V7 logit。未观察到的证据是 None / 掩码，不伪造工具数值；没有可用追加信息时保持 V7 评分。

每个模型输出经严格 JSON 白名单、预算和有限值校验。不接受执行命令、网络访问、任意未注册工具。模型请求只接收输入模式允许的内容、模型初始判断和白名单量化证据。候选 ID、文件名、真实标签、论文 ID、生成器、生成 Prompt 不传给 Agent。原论文/图内文字和模型解释按可能不可信数据处理。

### 融合算法
- 每个开发折内，按原 V7 固定 logistic regression 协议拟合基模型并算训练/测试折锚点。
- 对已观察的追加数值在训练折计算均值、标准差；标准化值截断到 [-3,3]。缺失数值使用零中心值，附加实际可用性掩码。
- 用训练折的 V7 logit 作固定 offset，训练无额外截距的 class-balanced logistic residual，L2=0.15（固定，不使用测试折选择）。
- 预测时 logit 修正限幅 ±1.0，最终 AI Score= sigmoid(V7 logit + clipped residual)，固定阈值 0.5。
- 每个消融变体独立拟合对应追加证据模型；所有组使用同一论文/候选/图像哈希连通分组五折。V7 对照直接使用同一核心模型的预测，与独立 V7 OOF 计算一致。
- 训练折的 V7 offset 是该折训练数据上拟合的分数；这是正则化分阶段学习，并非独立嵌套 OOF 残差校准。对应风险应在论文中报告。
- Dataset A 仅开发 OOF。Dataset B 只允许读取匹配模型、输入、协议和样本来源隔离的冻结 JSON 参数，禁止拟合；仍需人工审计语义近重复和真实标签可靠性。

## 3. 消融矩阵

| 组 | 初始 VLM | V7 核心特征 | 固定补充工具 | 自主规划 | 按需反思 |
|---|---|---|---|---|---|---|
| Baseline（自动） | 是 | 否 | 否 | 否 | 否 |
| v7（自动） | 是 | 是 | 否 | 否 | 否 |
| fixed_tools | 是 | 是 | texture + structure | 否 | 否 |
| no_planning | 是 | 是 | texture + structure | 否 | 是 |
| no_reflection | 是 | 是 | 否 | 是 | 否 |
| full | 是 | 是 | 否 | 是 | 是 |

no_reflection 共用 Full 的**初始规划**和第一批被选工具，但完全看不到由反思追加的工具、反思评分或文字。no_planning 使用事先固定的两个工具（不调用 Planner，且已达到最大工具预算），反思只由初始评分的不确定性触发。fixed_tools 不调用 Planner/Reflection，是两因素的额外固定工具对照。Full 允许依据初始规划和反思动态使用 0–2 个工具，因此不同策略的工具数与成本可能不同；必须同时报告工具成本和动作分布，不能把性能差异宣称为严格等预算因果效应。

## 4. 调用次数与恢复

- 单个 Full V8：正常模型步骤 2–4 次/图（基础 VLM 一次，Planner 一次，Reflection 0–2 次）；历史原始评分复用后新步骤 1–3 次/图。每个请求失败可重试 2 次，故实际 API 尝试次数可能更高。
- 批量消融：共享原始评分及已有工具、规划步骤；固定补充工具反思分支最多增加一次正常调用。不会为每个消融组重跑 Baseline。使用一个共享证据执行器串行采集，各组复用缓存，不启动五个相互重复的 API 实验。
- 每个完成的步骤写入校验和、输入签名及内容，重新运行时检查原始图像文件 SHA256、冻结 ID、模式、模型、原文哈希及完整配置；若证据有错误，不能静默当成不存在的“缺失特征”或跳过样本。
- 全样本证据收齐后才拟合并输出预测；连续 3 张异常暂停。report.json 记录当前执行新增 API 尝试、缓存命中、累计已验证成功步骤及各组逻辑调用成本。完全失败的请求计费未统计，故不能将日志次数直接当账单。
- 各路径可追踪规划是否动态（tool_path_distribution）及终止原因；若模型事实上反复选择相同工具、无人触发反思或 V8 不优于 V7，应如实报告。

## 5. 文件

```text
detection/v8_agent.py              # 真实 GPT/Qwen 规划和反思协议、动作执行器
detection/v8_tools.py              # 注册的补充像素工具
detection/v8_fusion.py             # 受约束的 V7 锚点 + 正则化追加证据融合
detection/v8_agent_experiment.py   # 统一样本、缓存、批量消融、OOF、独立测试
detection/v8_agent_ui.py           # 原工作台页面中的 V8 控制和结果展示
detection/agent_pages.py           # V8 默认；历史架构仍可选
detection/ablation_parallel.py     # V8 分支共享一次证据采集
test_v8_agent.py                   # Agent 行为、消融、泄漏、缓存、冻结模型等测试
```

结果存储：
- `data/detection/runs/<run-id>[_baseline/_v7/_fixed_tools/_no_planning/_no_reflection]/`：兼容历史格式的 config.json、predictions.jsonl、metrics.json、errors.csv。
- `data/detection/v8_agent_runs/<run-id>/`：run_config.json、checkpoints/、status.json、bundle.json、report.json、metrics.csv、paired_predictions.csv、Dataset A 的 frozen_model.json。

## 6. 对论文结果的边界

V8 不是提前保证改善准确率的后处理。当前已有历史 V7 开发 OOF 的改进证据，但 V8 的真实规划、验证增益需要在 160 张开发集合上实测；之后应冻结全部协议在未参与选择的 Dataset B 上验证。
本包的回归测试使用模拟 VLM 响应，真实执行补充像素工具、文件哈希、缓存、分组拟合和评分。没有实际调用 GPT/Qwen，没有使用用户本地真实图片/PDF，没有运行完整 Streamlit 页面，也没有生成新的 V8 实验性能指标。

## 已跑完但 Agent 实验列表找不到 V8

Agent 结果发现已改为按保存的 `config.json` 识别 `method=multi_agent`、Prompt 版本与阶段 ID，不再依赖实验名或前 3 张成功预测的 trace。已保存结果按 predictions.jsonl 的修改时间倒序排列，提供 V8 / V7 / 历史架构筛选。新运行完成或点击“查看已保存 V8 结果”会自动定位对应实验；同期 Direct Baseline 不会被列为 Agent。

在当前 V8 运行区，“当前 V8 实验保存状态”区分证据已收齐与最终预测已保存：
- `data/detection/runs/<实验ID>/predictions.jsonl` 是 Full Agent 的最终预测；
- `data/detection/runs/<实验ID>/config.json` 确认实验类型；
- `data/detection/v8_agent_runs/<实验ID>/status.json` 是证据采集状态，不代表最终融合和保存已经完成。
- 已保存预测时，直接查看结果，无需再次点击“开始 / 继续运行”。
- 如果只有阶段缓存，必须使用原 ID 和完全相同的模型、输入模式、冻结样本、历史来源及消融配置完成融合和落盘。页面可查看原始配置；已验证的步骤缓存会重用。缺失或无效步骤仍可能调用模型。

本次仅改进前端结果发现与状态展示，不修改 V8 模型调用、证据融合、消融定义或已有结果文件。

## V8 历史批次离线发布（修复只有 v8_agent_runs、runs 缺结果的情况）

V8 的步骤级运行数据与最终结果使用不同目录：

- `data/detection/v8_agent_runs/<ID>/`：run_config.json、checkpoints、status.json、bundle.json（证据齐全后）、report.json / paired_predictions.csv（融合后）。
- `data/detection/runs/<ID>/`：最终 Full Agent 的 config.json / predictions.jsonl / metrics.json / errors.csv。
- `data/detection/runs/<ID>_v7/` 和 `<ID>_baseline/`：同批次对照；批量消融还会写入各消融方法目录。

若只看到 v8_agent_runs 而尚未发布 runs：

1. 停止旧项目进程，覆盖本版源码，保留整个原 data 目录和 .env。
2. 在 Multi-Agent 检测或消融页面打开“V8 历史批次 / 离线发布结果（0 API）”。
3. 选择原来的 V8 实验 ID，点击“从缓存发布 / 恢复 runs 结果（0 API）”。系统读取原始冻结样本 ID、输入模式、模型、历史 Baseline 来源及全部消融配置，不使用当前另外选择的条件。
4. 完整且经过校验的缓存可重建原始逐图预测和完整 Agent trace。Dataset A 重新执行相同的分组 OOF/冻结参数计算；Dataset B 只使用原先已冻结的 A 模型。恢复后的 runs 自动进入现有结果列表、配对对比和消融实验页面。
5. 已有完整的 runs 预测和指标文件保持不变。阶段已有报告和 paired_predictions.csv 时验证恢复结果与历史指标/逐图预测一致；若只能恢复报告，页面可独立预览并下载已有阶段报告，但不伪造逐图预测。

也可以在原项目根目录执行（无需当前激活清单或 API 密钥）：

```powershell
python -m detection.v8_agent_experiment --run-id v8_gpt_i_d24e41148856 --publish-saved
```

该命令严格禁止所有新模型调用和视觉工具测量。若缺少或损坏任一步骤缓存、原始冻结样本或图片字节不可访问、原 Dataset B 冻结 A 模型不可访问、历史协议/融合数值与当前环境不匹配，恢复会停止并报告错误，不会自动转为在线续跑。不能仅将 stage 文件夹改名为 runs 或把 paired_predictions.csv 当作完整 predictions.jsonl。

成功恢复后另存 `v8_agent_runs/<ID>/publish_status.json`，记录此次实际新增模型步骤、API 尝试和工具测量均为 0。原阶段报告存在时保留原始运行成本，离线恢复操作不会抹掉历史成本。只有用户主动使用“开始 / 继续运行”才会允许补做缺失的模型步骤。
