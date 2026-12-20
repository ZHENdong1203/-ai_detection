# V8 + 伙伴增强 Baseline 整合版

## 升级与运行

1. 退出之前的 Streamlit。备份工程（尤其是 data、.env、.venv），将本 ZIP 解压到原工程根目录覆盖同名源码。**不要删除原 data/ 或 .env**；压缩包没有包含实际图片、PDF、API Key 或用户本地实验数据。
2. 沿用原有虚拟环境。若提示缺少依赖，在项目根目录运行 `python -m pip install -r requirements.txt`。
3. `python -m streamlit run app.py`，进入检测模块 → 统一实验样本集。确认已激活原 160 张（Human 80，AI 80，seed=42）或使用“恢复并补齐历史 160 张”。图文模式仅使用原论文 caption/context，不编造文本。恢复操作需要本地原图和原始材料。
4. 进入新增的“增强 Baseline 与对比”页面。选定 Image-only 或 Image + Caption + Context，选择 GPT（推荐用于与伙伴原始 GPT 方法对比）或 Qwen 的 SC/Multi-Step/Structured；双模型 ensemble 始终使用 GPT+Qwen。
5. 选择所需增强实验。若现有 GPT/Qwen Direct Baseline 的模型、Prompt、冻结样本、哈希及输入模式通过完整校验，可选择复用；否则重新调用。Image-only 支持仅文本或路径变更后的历史清单迁移（图片及其他元数据不变）。图文模式只能复用文本完全一致的清单。没有验证过的历史预测不进入实验。
6. 点击“开始 / 继续批量 Baseline”。如需控制成本，设置“本次最多新增模型步骤”。使用相同批次 ID、模型、输入、方法及历史来源续跑。若计费状态不明，先核实供应商账单才能勾选确认继续。
7. 在本页面下方选择已有 Direct、增强 Baseline、V7、V8 及消融组，下载全方法指标、逐图配对表。切换图文模式后再跑同一批图片。两个模式分开展示。
8. 原有 Multi-Agent 检测 → V8 及 Multi-Agent 消融实验页面保持不变；可利用新生成的 Direct Baseline 作为原始 VLM 对照，继续实际规划/工具/反思 Agent 实验。

## 新增方法

| 方法 | 算法 | 每张图片逻辑模型调用 |
|---|---|---:|
| Direct GPT / Qwen | 现有原始 VLM 单次判断，保持 Prompt 不变 | 1 |
| Ensemble OR | GPT 或 Qwen 判断 AI 则为 AI；AUROC 探索分数取两者最大值 | 2 |
| Ensemble AND | 两者均判断 AI 才为 AI；AUROC 探索分数取两者最小值 | 2 |
| Ensemble Equal | 两个 AI score 等权平均，阈值 0.5 | 2 |
| Ensemble Weighted | 0.7 × GPT + 0.3 × Qwen，阈值 0.5（伙伴原固定权重） | 2 |
| SC-1 | 与其他 SC 组共享的第一次独立推理 | 1 |
| SC-3 | 前三次推理的多数票 | 3 |
| SC-5 | 五次推理的多数票 | 5 |
| Multi-Step | Evidence → Verify → Final（每步使用原图） | 3 |
| Single VLM Structured | 在一次调用内结构化提取、核验并判断 | 1 |

SC 温度=1、max_tokens=512；Multi-Step/Structured 温度=1、max_tokens=1024、JSON 输出，保留伙伴 V2 prompts。供应商接口可能因模型不支持 temperature 或 JSON mode 拒绝请求；请使用支持这些参数的模型，不自动静默改变实验条件。需复现伙伴 full 版本的固定模型快照时，设置相同的 DETECT_GPT_MODEL，并重新运行对应 Direct/增强/Agent。所有组的输出 config 存储模型名、输入和协议；增强步骤保存供应商返回的 model 名（如果提供）。

伙伴原始代码保留于 partner_reference（仅供查看对照）。其 n160、full cohort 各自抽样与固定输出目录不用于新实验，避免 160 张样本被换图。全量 cohort 的同类实验可通过统一样本集选择 Full Dataset 激活后再跑。伙伴代码包没有原始预测输出，因此未导入固定统计数值/排行。

## 请求共享与成本

全部 9 种方法从零开始：一组 GPT 和 Qwen Direct（两次）、五次 SC、三次 Multi-Step、一次 Structured，合计每图 11 个不同模型步骤。160 张最多 1760 个正常步骤；两个 Direct 均已完整匹配历史时，每图降为 9 步（1440）。四种 ensemble 不新增推理；SC-1/3/5 不重复独立运行。选择 GPT 与 Qwen 各自跑 SC/Multi-Step/Structured 时需要分别执行批次；Direct 结果可复用。

单个方法的逻辑 API 调用、token 与延时不等于批次实际新增费用；去重批次成本见 report.json。已知失败的 token 与计费状态不明的请求单独列示。报告不推测 API 失败是否已付费。并行启动同一批次 ID 的两个进程不受支持。

## 论文评估口径

- 同一内容寻址的固定清单、完整 Image ID、哈希及输入方式，才能进入同一个配对排名；历史图文内容不一致不得复用。
- 全样本 Accuracy / Macro-F1 / Recall / FPR 分母包括未完成、失败与拒判的样本；同时提供 coverage、共同有效样本指标和 McNemar 精确检验（未作多重比较校正）。
- AI score 是由模型自报 confidence、集成规则或投票比例计算的探索分数，并非校准概率。AUROC 仅在有效的双类预测上计算。
- SC 的 agreement / unanimous_rate 体现一致性，不代表准确性。必须同时评估 Human FPR 和 AI Recall。
- Dataset A = 开发诊断；原 V8 使用论文/候选/图像哈希分组 OOF。Dataset B = 独立最终测试，V8 使用冻结 A 融合模型。不能把 A 上的优化或挑选方法宣称为独立泛化；不能承诺 V8 超过所有基线。
- 固定权重与同样本比较不使用当前测试标签调参。冻结方法后可在独立 B 上复验。

## 文件输出

- data/detection/runs/<batch_id>_<variant>/：config.json、predictions.jsonl、metrics.json、errors.csv；兼容统一评估与现有结果查看。
- data/detection/enhanced_baseline_runs/<batch_id>/：run_config.json、checkpoints/<hash>.json、report.json、metrics.csv、failed_calls.jsonl（如发生）。
- data/detection/v8_agent_runs/<run_id>/：兼容现有 Agent 步骤与消融输出。Windows 长路径修复为短默认 ID + 扁平 SHA256 checkpoint 文件名；原嵌套 checkpoint 若校验匹配可自动迁移。不改变模型、工具选择或融合公式。若路径仍过长，将提示缩短 ID / 项目路径。旧 ID 的实验须保持原配置再续跑。

## CLI（可选）

```powershell
python -m detection.enhanced_baseline --provider gpt --input-mode image_only --run-id eb_gpt_i_v1 --methods ensemble_or ensemble_and ensemble_equal ensemble_weighted sc1 sc3 sc5 multi_step structured
```

可附 `--gpt-history "data/detection/runs/<GPT Direct 实验名>"` 和 `--qwen-history "data/detection/runs/<Qwen Direct 实验名>"`；`--max-new-steps 30` 可检查运行与缓存；同一 ID 继续时使用原配置。完成部分样本/主动暂停会以非零退出码返回，但保存 checkpoint，CLI 重跑即可。

## 源码与测试

- detection/enhanced_baseline.py：规则、统一 API 步骤缓存、批次评估、CLI
- detection/partner_prompts.py：伙伴原多阶段 prompts/解析策略
- detection/enhanced_baseline_ui.py：前端运行、配对评估和下载
- detection/portable_paths.py：短路径、兼容旧 checkpoint、运行前路径检查
- test_enhanced_baseline.py：离线测试（模拟 API）；test_v8_agent.py：真实 V8 执行管线的模拟 API 与旧路径迁移回归
- reports/PARTNER_BASELINES_TEST_SUMMARY.txt：执行记录与限制

实际 Windows 环境、Streamlit 浏览器运行及真实 GPT/Qwen 准确率仍需在用户本机验证。

## 结果展示统一版

原 Baseline 和增强 Baseline 现在由同一个 `detection/baseline_result_ui.py` 渲染单次结果：
- 全样本评价和 Coverage；8 项有效预测指标卡（Accuracy、AI Precision、AI Recall、Human FPR、AI F1、Balanced Acc、Macro F1、AUROC）。
- Human / AI 混淆矩阵、生成器 / Prompt 模式及组合分组的 AI 检出率。
- 错误案例图片、模型理由、Caption、Context；下载单次指标 JSON、有效预测 JSONL、错误案例 CSV。
- 部分结果会明确标示覆盖率及失败/拒判，另提供含非有效记录的 JSONL；缺失图片仍可浏览文本。
- 增强 Baseline 页面单独提供 SC / Ensemble / Multi-Step / Structured 实验选择器及逐图推理轨迹；批次汇总与 API 开销折叠展示，同样本多方法排行与配对检验继续保留在下方。
- 已保存结果可直接读取，切换历史实验不触发 API；选中“显示其他样本集 / 输入模式的历史增强 Baseline”可查看旧结果，配对比较仍强制匹配当前样本集和输入模式。
- 本次只调整结果展示与读取层，不改变预测方法、融合规则、样本集、消融或缓存。覆盖源码后重启 Streamlit，不必重新运行之前的实验。
