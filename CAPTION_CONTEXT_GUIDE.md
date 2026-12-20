# Caption / Context 与历史 160 张固定样本

## 使用方式（保留原项目 data 与 .env）

将本压缩包的代码覆盖原项目目录（不要删除既有 data、PDF、图片、运行结果或 .env），在原环境执行：

```shell
python -m pip install -r requirements.txt
streamlit run app.py
```

1. **数据概览** → **补齐历史 AI 生成记录的 Caption / Context**：按 Candidate ID 找到原论文，更新原有 generations.jsonl；先备份旧记录，再原子写入，不重新生图。请确保没有其他生成任务正在写此文件。为存在的生成图片同时写入同名 `.metadata.json`，不会修改 PNG。
2. **AI 图检测 Benchmark → 统一实验样本集** → **恢复并补齐历史 160 张**：直接读项目内置的原始冻结清单，不再次抽样，验证 160 张图片的 SHA256，只补齐缺失原文。成功后自动激活新清单，可下载完整 JSON 及迁移审计。
3. 若需对其他已经激活的 Dataset A 样本集补齐文本，使用同处 **补齐当前激活样本集**。这不会把其他样本集变为历史 160 张。
4. **Multi-Agent 检测** → V8（默认）或 V7 对照 → **Image + Caption + Context (Caption-Context)**。也保留 Image Only。Baseline 和消融仍使用同一激活清单。

也可在项目根目录执行：

```shell
python pipeline.py backfill-text
python -m detection.frozen_text --activate
```

两条命令均不调用模型、不重新生成图。第二条命令会输出迁移审计；如有缺失文本或图片校验失败，返回非零退出码，不创建/激活新清单。移迁审计保存在 data/detection/sample_sets/text_migrations/。

## 历史 160 张的核实结果

历史运行结果中的冻结字段可以精确重建原清单，SHA256 内容地址为：
set_2535d5acf5bef31d472f2daa172b75f195ba82230af233c95cc1b6510a531642。
原采样策略为 Balanced Stratified，seed=42，Human 80 + AI 80；四个历史运行的 Image ID、图片 SHA256、Caption、Context 一致（GPT V6 有 1 条重复预测记录，按 Image ID 去重核实）。

| 标签 | 张数 | Caption 非空 | Context 非空 |
|---|---:|---:|---:|
| Human | 80 | 80 | 78 |
| AI | 80 | 80 | 78 |
| 合计 | 160 | 160 | 156 |

内置 frozen_160/ 中的 JSON 是上述真实历史清单，不包含图片文件。原始记录仅缺四张图片的 Context，分别来自两张来源架构图：

* 2022 ICLR、paper_id=15fd463d48723158、Figure 8、PDF 第 13 页：1 张 Human、2 张 AI。默认本地 PDF 路径 data/pdfs/2022/15fd463d48723158.pdf。
* 2021 ICLR、paper_id=a4e8a809d77c18f3、Figure 9、PDF 第 15 页：1 张 Human。默认本地 PDF 路径 data/pdfs/2021/a4e8a809d77c18f3.pdf。

历史结果压缩包没有原 images / PDFs、没有这两个 Figure 的正文。不能把生成 Prompt、AI 生成描述或重复 Caption 当作原论文正文。恢复流程优先保留历史真实非空文本；缺失的文本按同一 Candidate ID 的冻结样本、候选记录、唯一且来源匹配的历史生成文本快照、原论文 PDF 补齐。若没有明确图号引用和方法章节，使用 Figure 所在 PDF 页的实际正文（如页面没有可用正文，尝试相邻页），审计标记 pdf_figure_page_body；不能说是明确图号引用。若正文始终缺失，请补充 PDF/候选记录后再次运行。只有完整文字和 160 张图片的哈希均验证才激活。

## 生成链路、实验公平性

* 新生成图的 Caption、Context 继承同一个原始 Candidate，所有生图 provider 和四种模式一致；不是重新为 AI 图用 VLM 造图注。每次成功生成保存 PNG、JSONL 记录、独立 metadata JSON。
* 数据导出和 Benchmark 对 Human/AI 使用同一原论文文本；历史记录回填时保留失败和重复记录，不改变任何生成图。
* 文本补齐改变清单内容，因此产生新的内容地址 ID；原历史 ID 和结果均保留。图片路径若迁移，也会改变清单 ID，但图片 SHA256 必须一致。
* 如要复用历史 Image Only baseline，先在 Benchmark 页面以新固定集合运行对应 Baseline 并启用历史复用：相同模型、Prompt 和图片身份满足校验时会重用旧预测，不重复调用。V7 若手动选择复用完整历史 Baseline，则选新清单对应 Baseline。Context-Aware 的新文本改变输入，不能复用 Image Only 或旧文本的预测，应重新运行对应 Baseline 和 Agent。
* Dataset A 仍然是开发集；V7 OOF 仍需独立 Dataset B 验证后才可用于独立泛化性能结论。本次没有调用实际 API，未产生新的检测分数。
