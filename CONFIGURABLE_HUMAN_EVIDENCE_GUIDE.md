# Agent 版本与人工证据可配置实验

## 使用方法

覆盖原项目代码（完整 ZIP），**保留 data/、.env、frozen_160、A01/A02 标注和所有历史实验目录**。继续运行 `streamlit run app.py`。

### Agent 页面

| 版本 | 人工证据开关 | 实际方法 | 输出 |
|---|---|---|---|
| V8.1（原版） | 不适用 | 原 V8.1 规划、冲突门控、独立反思及融合 | Full，原版本/原协议 |
| V8.2 | 关闭 | V8.2 图像规划、工具执行、门控、反思及融合；不发送七维知识/结构化证据要求 | w/o Human Evidence |
| V8.2 | 开启（默认） | V8.2 + 七类人工证据引导 + 可用的来源隔离标注优先级 | Full Agent |

模型、输入（Image-only / Image + Caption + Context）、基线复用参数保留。V8.1 原版和 V8.2 开启仍使用原来的默认实验 ID 规则，关闭使用新的独立 ID，防止覆盖；同 ID 同配置续跑。切换开关后配置 ID 自动变化，原结果可在同一结果列表中选择；新关闭组的预测文件位于 `data/detection/runs/<run-id>_no_human_evidence/` （V8.2 中间状态仍在 v82_agent_runs）。代码不会重命名或删除历史 run 文件。不同架构的实验 ID 不可复用。

对新建的 V8.2 独立关闭运行，不读取本地人工标注文件，可以没有那 250 张标注数据；从旧缓存恢复或 B 冻结模型时保留原签名中的 Profile，关闭分支仍不会接收这些知识。不改变 V8.1/V8.2 原有模型提示协议或融合方法。

### 消融实验页面

- **V8.1 完整消融**：原 V8.1 所有组，保持原实验协议和历史默认 ID。
- **V8.2 人工证据专项对照（推荐）**：在同一批执行 V8.2 Full 与 w/o Human Evidence（自动包含 Direct VLM 和 V7 对照）。共享相同原始 Baseline、核心特征、冻结样本、源分组折、工具预算、门控规则、模型和融合算法。单独拟合各组残差；不能共享对方专用的规划/复核结果。开启组的七维引导与结构化检查要求共同作为待检验模块。
- **V8.2 完整消融**：原 V8.2 所有组，仍保留原 ID 与原协议。
- **专项 + 标注优先级消融（可选）**：Full、w/o Human Evidence 与 Rubric Only，后者保留七维规则和检查输出，但移除实际安全标注产生的重点检查优先级。如果实际没有符合条件的优先维度，额外组没有意义，程序提示并拒绝无意义的实验。

### CLI（可选）

```bash
python -m detection.v81_agent_experiment --provider gpt --input-mode image_only --run-id v81_original_01
python -m detection.v82_agent_experiment --provider gpt --input-mode image_only --run-id v82_off_01 --human-evidence off
python -m detection.v82_agent_experiment --provider gpt --input-mode image_only --run-id v82_on_01 --human-evidence on
python -m detection.v82_agent_experiment --provider gpt --input-mode image_only --run-id v82_evidence_pair_01 --human-evidence paired
```

原来的 --batch / --focus-ablation（完整消融）和 --publish-saved 参数继续支持。已有同批 Full + no_human_evidence 的旧 V8.2 消融结果可以直接用于新专项结果展示，无需重新调用 API；若只有分开运行的两个结果，版本概览可做描述性比较，专项主对照应选择同批运行。历史 Baseline 可复用；CLI 明确指定 --baseline-path。

## 论文中的三个关键对照

| Comparison | Research Question |
|---|---|
| V8.1 vs V8.2 w/o Human Evidence | 规划阶段直接看图等架构更新的整体影响（若分开运行，模型随机性和其他运行因素仍可能影响） |
| V8.2 w/o Human Evidence vs V8.2 Full | 同一架构中七维引导、结构化检查与可用标注优先级模块作为整体的贡献 |
| V8.2 Rubric Only vs V8.2 Full | 额外安全人工标注统计形成的优先检查维度是否有增益（需实际存在有效优先维度） |

**不能把 V8.1 和 V8.2 Full 的全部差异直接归因于人工证据**：上一版 V8.2 的规划 Agent 也改为直接看原图，而 V8.1 只看初判描述和数值。在论文中可以保留两个版本的结果，但必须用 V8.2 同批开启/关闭作为主要模块消融。实际开关组区别包含额外结构化输出要求，因此解释为证据引导模块的整体效果，而非单独某条 prompt 的因果效果。

## 结果与下载

Agent 与消融页面保持原有分类指标及 Baseline 对比，新增“Agent 版本与人工证据效果”：

1. 版本概览：同一模型、输入、文本、图片、特征方案及评估模式下，按版本和证据配置展示最新完整（或当前明确选择）结果。不是按最高分选择。
2. 专项同批对比：必须是完整 V8.2 Full 与 w/o Human Evidence、同一 stage、bundle hash、Profile hash、Baseline run、模型和冻结样本；逐图核查相同折和 Anchor 评分、真实启用标记，才计算专项效果。Accuracy、Macro F1、Balanced Accuracy、AI Recall、Human FPR、AUROC、Coverage 均显示“开启 − 关闭”（百分点），包括负增益。
3. 逐图诊断：修正、恶化、预测改变数、AI 与 Human 各自的变化；图像级 McNemar 精确检验和按论文/来源组的 bootstrap 95% 区间（探索性，条件于保存的预测）。
4. 逻辑调用成本：API、补充工具、反思调用/率、token；不把嵌套训练候选的实际并集调用等同于单路径开销。
5. 导出 `agent_versions.csv` 与 `human_evidence_effect.csv`，后者包含配对指标、置信区间、成本，以及实验配置、知识模式和安全标注数量/优先级等来源信息。直接使用已有持久化预测，无额外模型调用、不改分类结果。

例如论文可写：“在人为证据模块消融中，固定其他架构和实验设置，对比 Full 与 w/o Human Evidence。若准确率提升、AI recall 增加、Human FPR 降低，则分别报告具体百分点以及配对修正/退化数；如出现下降或差异不明显，也如实报告。” 不预填任何效果数字。若 Profile 未产生优先维度，不声称使用了实际标注统计提升检测；此时 Full 的启用只代表七类通用检查规则与结构化证据。

原固定 160 张仍为 Dataset A 开发 OOF；最终在独立 Dataset B 上用锁定的训练模型/知识验证。该版本只调整配置、执行路由、关闭分支的标注文件访问和结果分析，没有重新训练历史模型或改变其输出；实际 160 张和 250 张图片仍需在用户环境运行。
