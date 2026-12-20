# 统一实验样本集与配对评估

## 启动及迁移
1. 解压项目，将源码覆盖到原项目的备份副本。保留原项目的 .env、data、图片文件、历史 runs；本压缩包不包含真实实验数据。
2. 安装依赖：`python -m pip install -r requirements.txt`。
3. 启动：`streamlit run app.py`（Windows 也可使用原来的 start_web.bat）。
4. 「AI 图检测 Benchmark → Benchmark 与人工标注」先构建 Dataset A（已有清单则无需重建）。
5. 进入「统一实验样本集」，默认 Paired Balanced Stratified / Human 80 / AI 80 / seed 42，点击创建并激活。若有效配对不足 80，系统明确拒绝，不静默降低样本数。可切换 Balanced Stratified，或明确创建较小实验清单。
6. 分别进入 Baseline、Multi-Agent 检测、Multi-Agent 消融实验。三者读取当前激活的冻结清单，不再独立抽样。每次运行的 config.json 保存 sample_set_id、完整 image_ids；后端拒绝子集和篡改清单。改变样本集或配置需使用新的实验 ID。
7. Agent V6 的小样本试运行请通过创建单独的小样本集实现；重放只允许对应完整冻结清单和执行时哈希的历史 V5。

## 抽样方式
- Paired Balanced Stratified：每个 candidate_id 选一张 Human 原图和一张 AI 生成图。先用原项目约束分层分配器平衡生成器 / 模式，再从配对集合按 AI 联合分层选取指定对数。
- Balanced Stratified：Human 与 AI 独立按类别定额抽样，AI 在 generator × mode 联合分层之间轮流取样（不是按原始频率比例抽样）。不要求原图与生成图成对。
- Full：显式冻结完整数据集，不应用 80/80 定额。适合独立 Dataset B；Dataset B 缺少 candidate_id 时不支持 Paired。
- 分层受实际可用数据限制，不承诺每个生成器组合绝对相等。
- 每个冻结清单存储于 data/detection/sample_sets/set_<SHA256>.json，标识覆盖策略、种子、数据来源、完整图片元数据和执行输入哈希。active.txt 是当前激活指针；切换该指针不改旧清单或旧实验。样本集包含绝对图片路径，迁移机器后若路径失效需恢复图片路径或创建新清单。
- 保存时记录图片文件 SHA256；执行前校验整组，逐图调用前后复核。图片被重新生成、修改或丢失时，旧样本集不能继续运行。此校验不提供对外部恶意并发修改的原子快照保障，运行时请勿修改原图。

## 缓存复用
Baseline 默认尝试复用已保存成功记录。要求 image_id、图片 SHA256、标签、数据集/候选/生成器/模式、provider、model、input_mode、prompt_version 和 prompt_hash 一致；context_aware 还要求 Caption/Context 一致。跨实验复用保留 reused_from，未命中则重新请求模型。旧版本没有执行时 SHA256，不能通过事后计算当前图片哈希证明历史图片相同，因此不能安全复用；可以继续查看旧预测和描述性对比。新版本不覆盖旧实验配置。
缓存记录中的 latency_s / token 是原推理时成本，并非此次缓存读取成本。

## 评价
- 全样本 Accuracy = 正确数 / 冻结样本数；拒判、失败、缺失、身份冲突都不是正确预测。
- Coverage = 有效二分类预测 / 冻结样本数；拒判率 = 正常执行但未给出二分类预测 / 冻结样本数。
- 全样本类别召回率以该类所有冻结样本为分母；全样本 Macro-F1 的类别召回含拒判、失败及未执行造成的未正确识别，精确率只使用实际预测；Human FPR 以全体 Human 为分母，仅计明确误判为 AI 的记录。
- 共同有效样本：按 Image ID、标签、生成元数据、哈希匹配且各实验都有效预测；两组使用完全相同 ID 顺序重新计算所有指标。旧记录缺少哈希或使用不同清单时仅作描述性比较，不给出全样本配对分母。
- 配对审计包含缺失、拒判、执行失败、标签/元数据及哈希冲突、预测、分数、错误迁移与 CSV 导出。
- McNemar 使用精确双侧二项检验。论文内相关性可能违反独立假设；结果用于探索而非正式因果或泛化证明。开发集不能反复调参后当作独立测试。
- AUROC/ROC/阈值分析共用 ai_score 提取规则：优先使用明确 AI 分数，否则根据预测方向转换 confidence；要求分数在 0–1。阈值扫描可包含具有有效 AI 分数的拒判记录，分类 AUROC 使用有效预测。
- 不同基础模型、提供方、输入模式的结果仅描述性比较。自动结论区分 AI Recall 和 Human FPR 权衡、核心指标变化及统计证据，不直接宣称架构有效。

## 测试
`python -m unittest discover -v`
实测 15 项单元测试全部通过（含原项目 7 项、新增 8 项）；使用模拟检测器验证 Baseline 缓存命中、Agent 拒判、批量并行实验和相同样本清单。Streamlit AppTest 对四个入口及 Agent/Baseline 对比进行了合成数据烟雾测试，无页面异常。未调用真实付费模型 API，也未获得用户原始 1039 张/160 张实验记录。
