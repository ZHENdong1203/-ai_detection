# 论文原图入口 · 2024–2025

在解压后的主项目根目录（与 app.py 同级）打开 PowerShell。建议先在新目录测试。主项目已有的 data 和 .env 保留在本地。新入口只读写 data/original_2024_2025。默认数据概览仍统计 2023 年及以前。

1. 使用原来的 Python 环境，执行以下命令。把引号内的示例路径改成旧工作台的 data 绝对路径。
   
       python -m pip install -r requirements.txt
       python import_originals.py "D:\旧工作台\data"
       python -m streamlit run app.py

2. 脚本从旧 data 复制四个 JSONL、candidates 图片和 pdfs 论文，保留旧目录，不覆盖目标文件。如出现冲突，先核对版本。若没有旧目录，可把 original_metadata.zip 解压到 app.py 同级查看记录。仅有记录时无法查看真实图片、导出或重裁。旧路径 data\candidates 和 data\pdfs 自动映射到独立目录，不用改 JSONL。
3. 左侧选择「论文原图入口 · 2024–2025」。初始应有 1350 张候选、413 张通过。先导出 2 张，解压后打开 index.html，对照负责人 Excel。不要把 Excel 发给盲审人员。实际图片缺失时按提示补齐。
4. GitHub 建议新建分支，只提交 app.py、requirements.txt、originals/、import_originals.py、ORIGINALS.md。基于收到的主项目快照，若远端已有更新，请仅合并相应差异。不要提交 .env、data 或个人配置。
5. 确认有权共享图片和论文、仓库可见性合适且目标子目录没有同名新版文件后，再上传到 Hugging Face。以下命令在主项目根目录运行，最后一条会向远端写入，名称相同的文件可能被更新。若无 PDF 分发权限，请保留在本地，上传时加 --exclude "pdfs/**"。

       python -m pip install -U huggingface_hub
       hf auth login
       hf upload orangecat9420/ai_detection_data data/original_2024_2025 data/original_2024_2025 --repo-type dataset

团队成员可用以下命令在新的项目副本中获取该目录，已有本地审核记录时先备份。

    hf download orangecat9420/ai_detection_data --repo-type dataset --include "data/original_2024_2025/**" --local-dir .
