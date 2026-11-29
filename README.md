# ArchDiagram Dataset Builder — CVPR 人工/AI 架构图配对数据集

本项目提供 **CVF 论文抓取 → PDF 架构图候选裁剪 → Streamlit 人工审核 → OpenAI 图像编辑重绘 → JSONL 导出** 的可运行起点。

## 重要限制

- **不能保证 2022 年以前的论文图 100% 为人工绘制**；只能作为高置信度来源，需人工核验。2024–2025 年的原图一律标记 `unverified_original`，不能直接当 Human 负样本。
- **自动提图是启发式算法，不是完美的图像分割**。PDF 架构图常为矢量元素，程序根据 `Figure N:` caption 位置向上裁剪；跨栏、跨页、caption 在图上方、正文干扰可能导致裁剪错误。请逐张审核，必要时修改 `crop_above_caption()` 并重新提取。
- **Method 文本只是自动截取的候选段落**，不保证完整、对应或纯净。生成前必须审核内容；不应将未经核实的文字当作准确的论文 Method。
- 当前生成仅支持 `image_and_text`，不是 text-only 对照。图像编辑 API 可能改动，需检查你账户可用的模型和 SDK；费用由你的 API 账户承担。
- AI 图可能改动模块名称或连接，必须人工核对语义保真度。不要把“结构错误”直接当作 AI 来源的判据。
- 抓取前遵守网站 robots、访问条款和论文版权/许可；控制请求频率，不能擅自公开再分发无授权的论文图。
- CVF 页面 HTML 结构和 SDK 参数可能变化；本代码是第一版工程模板，**未对所有年份、所有 PDF 和 API 实际调用做端到端验证**。

## Windows PowerShell 安装

建议 Python 3.11。

```powershell
cd archdiagram_dataset
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

编辑 `.env`：

```text
OPENAI_API_KEY=你的API_KEY
OPENAI_IMAGE_MODEL=gpt-image-1
```

不要将 `.env` 提交到 GitHub。

## 1. 抓取 Human 候选来源

```powershell
python pipeline.py crawl --years 2021 2022 --limit 20
```

`--limit` 是**每个年份成功下载的论文数**。先测试 20 篇，再扩大到几百篇。程序增量写入 `data/papers.jsonl`，已抓取的论文不会重复下载。论文索引来源： https://openaccess.thecvf.com/ 。

## 2. PDF 提取架构图候选

```powershell
python pipeline.py extract --dpi 200
```

程序查找 Figure caption、架构相关关键词，并将 caption 上方的区域渲染成 PNG。保存 `data/candidates/` 和 `data/candidates.jsonl`。

## 3. 人工审核

```powershell
streamlit run app.py
```

浏览器中逐张批准或拒绝。只批准 **完整、清晰、单独的模型/系统架构图**，确认裁剪没有混入其他图、正文或丢失重要模块。审核状态保存在 `data/reviews.jsonl`。

## 4. AI 重新绘图

```powershell
python pipeline.py generate --limit 5 --model gpt-image-1
```

默认输入：**原始架构图 + 原 Caption + 自动提取的 Method 候选文本**。需要可用的 OpenAI API Key、图像编辑模型访问权限、网络和 API 额度。生成失败会记录错误，可重试。注意：同一模型的成功样本会跳过，失败记录不会阻止重试。

如果你想换成其他生成器，可修改 `generate()` 内的 `client.images.edit()` 调用，同时保留 prompt、模型版本和输出路径。

## 5. 导出数据集

```powershell
python pipeline.py export
```

得到 `data/dataset.jsonl`。每行一组原图/AI 图，包含论文 ID、年份、来源、caption、method_context、prompt、生成模型、文件路径和标签。

## 2024–2025 论文

```powershell
python pipeline.py crawl --years 2024 2025 --limit 20
python pipeline.py extract
streamlit run app.py
python pipeline.py generate --limit 10
python pipeline.py export
```

这些年份的 **AI 生成图可用于 AI 类**，但原图的 `original_human_label` 为 `null`，不能未经确认加入 Human 类。

## 训练集划分建议

- 以 `paper_id` 分组划分，保证同一篇论文的所有图像和所有重绘版本只在一个划分内。
- 另设未见生成器测试集，不能仅在同一生成器的随机划分上报告性能。
- 控制年份、论文领域、图像分辨率、PDF 渲染方式、图像质量和绘图风格等混杂变量。
- 为每个生成图添加人工结构保真评分，区分“AI 来源”与“明显生成错误”。

## 文件结构

```text
archdiagram_dataset/
  pipeline.py
  app.py
  requirements.txt
  .env.example
  README.md
  data/                   # 运行后自动创建
    papers.jsonl
    candidates.jsonl
    reviews.jsonl
    generations.jsonl
    dataset.jsonl
    pdfs/
    candidates/
    generated/
```

## 双入口（新增）

`entrypoints.py` 提供相互隔离的两个数据来源：

- `human`：仅 2021–2022 原论文候选图，人工审核后导出为 `human_2021_2022.jsonl`（label=0，**高置信度而非保证人工绘制**）。
- `ai`：仅 2024–2025 原论文参考图，审核后调用图像编辑模型生成，导出 `ai_2024_2025.jsonl`（label=1）。**原始参考图不进入 Human 数据集**。

### CVF/CVPR 来源

```powershell
python entrypoints.py human crawl --source cvf --limit 20
python entrypoints.py human extract
streamlit run app.py
python entrypoints.py ai crawl --source cvf --limit 20
python entrypoints.py ai extract
streamlit run app.py
python entrypoints.py ai generate --limit 5 --model gpt-image-1
python entrypoints.py export
```

# 网页工作台

双击 `start_web.bat`，或在项目目录运行：

```powershell
python -m streamlit run app.py
```

浏览器打开终端显示的本地地址。网页提供数据统计、2021–2022 原图候选采集与审核、2024–2025 原图提取及模型生成、图库对照和数据导出。
ICLR 官网模式不调用 OpenReview API；PDF 不可用时按标题匹配 arXiv。生成使用 `.env` 的 `OPENAI_API_KEY`，仅处理已批准的对应年份候选，调用会产生费用。
统计按论文 ID、候选 ID 和成功的候选/模型组合去重，失败数表示失败尝试次数。2021–2022 年份仅用于高置信人工来源筛选，不保证图片确实由人工绘制。


会议来源：ICLR 官网、CVPR/CVF 官网、ICML/PMLR 官方论文集。网页默认全选三个会议，每个会议每年新增最多 20 篇论文。命令行支持 --source iclr-web、cvf、icml-web。

## Qwen 单模型评估

在 `.env` 设置 `QWEN_API_KEY`、`QWEN_BASE_URL`（服务提供的 OpenAI 兼容接口地址）、`QWEN_MODEL`（支持图像的 Qwen 视觉模型）。网页侧栏选择“Qwen 单模型评估”，创建快照后运行。可先每类测试 2 张，再用全部 61+61 张创建新快照。

结果在 `data/evaluations/<时间>/`，包含固定提示词、预处理配置、样本及图片哈希、原始回答和预测。运行中断可继续，已记录结果不重复调用。失败记录不会自动重试；可新建评估重新运行。密钥不保存到报告。准确率仅统计有效回答，需同时报告覆盖率；网页展示混淆矩阵、各类 precision/recall/F1、逐图误判理由及会议/年份诊断。模型置信度未经校准，理由仅供分析。两类绑定不同年份，且图片源有风格差异，不能把这些数据上的准确率解释为通用 AI 检测能力。
