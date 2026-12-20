# V8.1 Conflict-driven Independent-Reflection Agent

## 安装和运行

这是上一版简化项目的完整代码，不含用户本地 data 和 API 密钥。**停止旧 Streamlit 进程，覆盖原代码，并保留整个 data/ 与 .env**（尤其 sample_sets、runs、v8_agent_runs、enhanced_baseline_runs）。不重新抽样、不删除历史结果。

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

检测入口仍是三个页面：Baseline 实验、Agent 实验（V8.1）、消融实验。默认使用原冻结的 160 张 Human 80 / AI 80 图片、原生核心特征、GPT/Qwen、Image-only 或 Image+Caption+Context。所有 Baseline 方法及结果汇总保持不变。历史 V8 结果可以在结果下拉框中查看，但新运行固定使用 V8.1，自动生成 v81 或 v81abl 前缀实验 ID。

建议顺序：先选 GPT Image-only 或 Qwen Image-only，复用匹配的 Direct Baseline，点击消融页的批量运行（该批次已经包含 Full，因此不必先单独跑 Agent）。同配置同 ID 续跑。如要测试新的独立重复，选择新 ID。不要把 V8 旧 ID 填进 V8.1。

## 方法

1. Phase 1（初始证据）：原始 VLM 初判 / 可复用已校验历史 Direct Baseline → 固定 V7 原生核心像素特征 → 原 V8 planner 动态选择 0–2 个工具，或固定 texture + structure。
2. Phase 2（证据冲突门控）：保留原初始不确定性及 planner 复核请求，增加基础融合不确定性（绝对距 0.5 ≤ 0.15）、初判与基础判断二分类冲突、评分差 ≥ 0.35。0.15/0.35 为固定工程默认值，不是用 160 张图片的准确率搜索出的最优阈值。Qwen 历史消融记录中，使用保存的 OOF 基础评分做诊断，新规则候选 139 张，原规则 15 张；只是门控重筛，未验证新反思的准确率。
3. 独立反思：仍采用同一 GPT/Qwen backbone，但 prompt **不提供初始预测、原置信度、原解释、融合评分、触发原因或真实标签**。仅提供原图、可选论文文本、核心及补充工具测量值、当前可用工具和本次独立反思自己的历史动作。要求返回 AI score、uncertainty、human_evidence、ai_evidence、reason，以及 finish / inspect 动作。最多 2 个动态工具、2 次复核。保留原规划工具上限（不强行限制首轮为一个工具）；渐进式省工具的 P2 尚未开启，避免把已验证有效的额外证据强制移除。
4. 残差融合：V7 核心模型的 held-out anchor 不变；追加证据含原工具特征、独立 review.ai_score、review.uncertainty、review.score_disagreement（与初判分数的绝对差）及可用性掩码。残差模型仍使用类别平衡、L2=0.15、修正幅度限制 ±1；没有补充证据时保留锚点。训练残差的 offset 改为内部交叉拟合分数（原 V8 为训练折内拟合值），故 V8.1 对 V8 的总体区别不止门控一项，应使用同一 V8.1 内的消融解释模块贡献。

## 评估隔离

Dataset A 固定五折分组 OOF，按论文、候选和相同 SHA256 连通分组。每个外层训练折内再做四折分组交叉拟合：训练样本门控 / 残差训练使用其内部 held-out anchor；外层测试样本使用外层训练折拟合 anchor。所有统计、标准化、权重仅从相应训练折获得。预测分类阈值 0.5。所有外层折共享盲审缓存；仅对当前折实际允许的证据设为可用，候选的并集不等于该折会见到的证据。盲审输入不含折参数和任何标签，因此同一像素/论文文本与测量证据可共享。该方法是开发集 OOF，不是独立测试；冻结模型应在来源隔离、未参与调参的 Dataset B 验证。

## 七组消融（同批共享基础和工具缓存）

| 方法 | 工具 | 反思 | 门控 |
|---|---|---|---|
| Direct VLM | 无 | 无 | 无 |
| V7 | 核心特征 | 无 | 无 |
| Fixed Tools | 核心+固定 | 无 | 无 |
| w/o Planning | 核心+固定 | 独立 | 新门控，去掉 planner 请求 |
| w/o Conflict Gate | 核心+动态 | 独立 | 旧条件 |
| w/o Reflection | 核心+动态初始工具 | 无 | 无 |
| Full | 核心+动态 | 独立/可追加工具 | 新门控 |

w/o Reflection 对照包含移除复核带来的追加工具影响，并非严格等工具预算的纯反思评分对比。w/o Planning 与 Full 的工具选择策略可能产生不同成本。请报告 Accuracy、Macro F1、AUROC、召回、FPR、Coverage、实际 API / 逻辑 API、工具调用、反思率及逐图修正/回归。没有人为强制造成指标不同或提高。

实际采集可能对同一图片收集嵌套训练折、外层测试折和最终冻结模型所需复核候选的并集；各组报告的逻辑 API 次数只统计该组 held-out 路径，不等于账单。Full 新调用最多 1 baseline + 1 planner + 2 blind review；批量固定工具分支可能再增加 1 次独立复核，重试另计。复用 Direct 时省去初判费用。门控候选可能大幅增加，用户应预留成本；无提升保证。

## 文件及恢复

新模块：detection/v81_agent.py（控制器）、v81_fusion.py（嵌套融合）、v81_agent_experiment.py（采集、缓存、预测、冻结模型）、test_v81_agent.py。
- 中间步骤/报告：data/detection/v81_agent_runs/<ID>/。
- 最终结果：data/detection/runs/<ID>/ 及同批后缀目录。
- 前端首次打开自动尝试恢复 V8 与 V8.1 已收齐证据的历史批次，严格离线，无新 API。
- 已完成预测不覆盖；缓存损坏、原配置或原冻结图片不匹配会报错。相同实验 ID 续跑成功步骤；若原始基线目录不再可访问，已收齐缓存可离线发布，未收齐则需还原原基线。如缓存丢失且状态已标记完成，使用新的实验 ID，避免无意补付费请求。

可选命令行：
```powershell
python -m detection.v81_agent_experiment --run-id v81_manual --provider qwen --input-mode image_only --batch --baseline-path data/detection/runs/原Baseline目录
python -m detection.v81_agent_experiment --run-id v81_manual --publish-saved
python -m detection.v81_agent_experiment --run-id v81_b_test --provider qwen --sample-set set_实际B清单ID --frozen-model data/detection/v81_agent_runs/v81_manual/frozen_model.json --batch
```
最后一条需要预先冻结与 A 完全隔离的 B 样本清单、相同模型、Prompt、输入方式及消融组。省略 --baseline-path 会新调用初判模型。CLI Dataset B 使用冻结模型，不训练。默认界面始终固定 A 的原始160图片。

## 验证范围

离线测试使用模拟大模型响应、实际临时图片哈希和真实像素算子、训练/预测逻辑。验证冲突门控、盲审隔离、内层训练与外层测试隔离、批量消融、无 API 恢复、B 冻结推理和旧 V8 结果共存。没有真实 GPT/Qwen API 或用户原始160图片，故不能提供 V8.1 的真实性能保证。原始结果不修改。
