> 最新检测工作台支持 V8.1 原版、V8.2 人工证据开启/关闭，并保留历史结果。请先阅读 [配置与论文专项对比指南](CONFIGURABLE_HUMAN_EVIDENCE_GUIDE.md) 和 [V8.2 方法指南](V82_HUMAN_EVIDENCE_GUIDE.md)。

# 简化实验工作台（V8）
 
在现有项目目录覆盖代码文件即可。保留本地 `data/`（尤其原图、生成图、`data/detection/runs/`、sample_sets、v8_agent_runs、enhanced_baseline_runs）及 `.env`，不要删除或重建数据集。
 
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
 
在 “AI 图检测 Benchmark” 入口下只有三个页面：
 
- **Baseline 实验**：Direct VLM、4 个 Ensemble、SC-1/3/5、Multi-Step、Single VLM Structured；也可一次运行全部增强 Baseline。输入为 Image-only 或 Image + Caption + Context；配置模型、ID 和历史复用，点击开始/继续。汇总自动从现有 runs 读取完整配置与逐图预测；按方法/模型/输入/Prompt/文本版本展示最近完整结果（无完整结果时显示最近部分结果），并支持 CSV 下载。
- **Agent 实验（V8）**：固定 V8 原生核心特征，模型实际执行规划、按需视觉工具选择、反思和融合。不提供架构/版本/融合模型/目录选择。默认自动复用严格匹配的 Direct Baseline。显示 V8 指标、混淆矩阵、与同输入 Baseline 的全样本对比及共同有效样本配对检验。完整误判与轨迹、下载可按需展开。
- **消融实验**：同一批运行原始 Baseline、基础证据融合（对照）、固定工具、w/o Planning、w/o Reflection、Full Agent。共享步骤与模型调用，结果汇总及 Agent 对比一致。
 
## 固定样本与历史结果
 
唯一图片集合来自随项目附带的 `frozen_160/` 原始清单：Human 80、AI 80。任何清单只有在除文本、路径外所有样本字段一致时才可用于本工作台。启动优先选择有完整原论文文本且图片 SHA256 可验证的同一集合，原始清单自动注册供历史结果读取；迁移本地路径时仅接受原图哈希。文字不足时可在页面补齐原论文文本，若仍不完整则禁止以空文本执行 Caption-Context。Image-only 不受缺失文本影响。训练与抽样方式、测试集不在页面配置。
 
历史运行只读，不改原实验配置；新实验 ID 自动生成短且稳定的名称，可以输入原来的 ID 恢复相同配置。完整 V8 历史缓存若尚未发布到 runs，则初次打开 Agent 页面会尝试本地离线恢复（不发新模型请求）；若缓存不全，以原 ID 继续运行。离线恢复要求原样本、原配置和兼容的依赖版本，不覆盖冲突的历史结果。新模型运行仅在用户点击开始/继续时执行。增强 Baseline 若发现计费状态未知的历史请求，仍要求确认账单后续跑。
 
历史 Image-only 结果可跨仅文本/路径迁移的等价清单汇总；Caption-Context 比较要求文本完全一致。无有效固定清单、预测身份/哈希或配置不一致的历史结果不进入汇总。全样本分母恒为 160，失败/拒判/未完成不计正确。AUROC 仅统计有效预测、使用未校准分数。Dataset A 为开发集，V8 为固定分组 OOF，不能代替独立测试集。旧版标注/样本管理/证据工具与旧 Agent 算法文件均保留，但退出默认导航。
 
## 快速验证
```bash
python -m unittest test_simple_experiments -v
```
