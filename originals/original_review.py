"""Screen original paper figures and export the approved subset."""
import hashlib
import io
import json
import os
import random
import uuid
import tempfile

import fitz
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image
import streamlit as st

from . import pipeline as core

REVIEWS = core.DATA / 'original_figure_reviews.jsonl'
DECISIONS = ('通过', '需重新裁剪', '非架构图')


def load_reviews():
    return core.unique_rows(REVIEWS, 'candidate_id')


def image_path(row):
    return core.asset(row['image_path'])


def recrop(row):
    """Recover labels that touch the original crop edges from the PDF."""
    pdf = core.asset(row['pdf_path'])
    with fitz.open(pdf) as document:
        page = document[int(row['page']) - 1]
        bounds = fitz.Rect(row['crop_rect'])
        captions = [caption for caption in core.get_captions(page)
                    if caption['figure_no'] == row['figure_no']]
        bottom = min((caption['bbox'][1] - 1 for caption in captions
                      if caption['bbox'][1] >= bounds.y1), default=bounds.y1)
        top = bounds.y0
        nearby = fitz.Rect(bounds.x0 - 12, bounds.y0 - 16, bounds.x1 + 12, bounds.y1)
        for word in page.get_text('words'):
            box = fitz.Rect(word[:4])
            if box.intersects(nearby) and box.y0 < top < box.y1:
                bounds |= box
        clip = fitz.Rect(bounds.x0 - 3, bounds.y0 - 6, bounds.x1 + 3, min(bottom, bounds.y1)) & page.rect
        return page.get_pixmap(dpi=200, clip=clip, alpha=False).tobytes('png')


def replace_crop(path, png):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temp = Path(output.name)
    try:
        temp.write_bytes(png)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def select_export_items(approved, count, method, seed):
    # Stable ID ordering + explicit seed make a random subset reproducible.
    ordered = sorted(approved, key=lambda item: item[0])
    if not 1 <= count <= len(ordered):
        raise ValueError('导出张数超出范围')
    return (random.Random(seed).sample(ordered, count)
            if method == '随机抽样' else ordered[:count])


def export_package(items):
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as ExcelImage

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = '初审通过'
    sheet.append(['复审编号', '缩略图', '候选 ID', '论文', '年份', '会议',
                  '图号', 'PDF 页码', '论文链接', '图注', '初审备注'])
    sheet.freeze_panes = 'C2'
    for column, width in zip('ABCDEFGHIJK', (24, 28, 30, 55, 10, 12, 8, 10, 45, 60, 30)):
        sheet.column_dimensions[column].width = width

    archive = io.BytesIO()
    samples = []
    batch = uuid.uuid4().hex[:16]
    with ZipFile(archive, 'w', ZIP_DEFLATED) as package:
        for cid, row, review in items:
            sample = hashlib.sha256(cid.encode()).hexdigest()[:16]
            path = image_path(row)
            with Image.open(path) as source:
                preview = source.copy()
                preview.thumbnail((180, 100))
                thumbnail = io.BytesIO()
                preview.save(thumbnail, format='PNG')
            thumbnail.seek(0)
            sheet.append([sample, None, cid, row.get('title'), row.get('year'),
                          row.get('venue'), row.get('figure_no'), row.get('page'),
                          row.get('paper_url'), row.get('caption'), review.get('note')])
            for cell in sheet[sheet.max_row]:
                if isinstance(cell.value, str):
                    cell.data_type = 's'
            sheet.add_image(ExcelImage(thumbnail), f'B{sheet.max_row}')
            sheet.row_dimensions[sheet.max_row].height = 80
            with Image.open(path) as source:
                buf = io.BytesIO()
                source.convert('RGB').save(buf, format='PNG')
            package.writestr(f'images/{sample}.png', buf.getvalue())
            samples.append(sample)
        template = Path(__file__).with_name('expert_review.html').read_text(encoding='utf-8')
        package.writestr('index.html', template.replace('__SAMPLE_IDS__', json.dumps(samples)))
    sheet.auto_filter.ref = sheet.dimensions
    excel = io.BytesIO()
    workbook.save(excel)
    return excel.getvalue(), archive.getvalue(), batch


def render(group, export):
    reviews = load_reviews()
    if export:
        st.caption('仅导出初审通过的原图。专家意见通过匿名复审编号与 Excel 对照。')
        approved = [(cid, row, reviews[cid]) for cid, row in group.items()
                    if reviews.get(cid, {}).get('status') == '通过']
        if not approved:
            st.info('请先通过至少一张架构图。')
            return
        st.write(f'初审通过 {len(approved)} 张')
        count = st.number_input('本批导出图片数量', min_value=1, max_value=len(approved),
                                value=min(50, len(approved)), step=1, key='expert_export_count')
        method = st.radio('选图方式', ('随机抽样', '按候选 ID 顺序'), horizontal=True,
                          key='expert_export_method')
        seed = st.number_input('随机种子（相同种子、相同候选集可复现）', min_value=0,
                               value=42, step=1, disabled=method != '随机抽样',
                               key='expert_export_seed')
        chosen = select_export_items(approved, int(count), method, int(seed))
        missing = sum(not image_path(row).is_file() for _,row,_ in chosen)
        if missing:
            st.warning(f'本批缺少 {missing} 张图片，请补齐 data/original_2024_2025/candidates 后再导出。')
            return
        signature = ('offline-v2', tuple((cid,image_path(row).stat().st_mtime_ns,review.get('note')) for cid,row,review in chosen), method, int(seed))
        st.caption(f'本次导出 {len(chosen)} 张；离线网页、图片和 Excel 使用同一批图片及匿名编号。')
        cached = st.session_state.get('original_exports')
        if not isinstance(cached, dict) or cached.get('signature') != signature:
            st.session_state.pop('original_exports', None)
        if st.button('准备导出', type='primary'):
            st.session_state.pop('original_exports', None)
            try:
                with st.spinner('正在整理指定数量的图片与表格…'):
                    st.session_state.original_exports = {
                        'signature': signature, 'files': export_package(chosen)
                    }
            except (OSError, ImportError, ValueError) as error:
                st.error(f'导出失败：{error}')
        if 'original_exports' in st.session_state:
            excel, archive, batch = st.session_state.original_exports['files']
            st.success(f'批次 {batch} · {len(chosen)} 张，已准备完成')
            st.download_button('下载 Excel（负责人留存）', excel, f'approved_originals_{batch}.xlsx',
                               'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
            st.download_button('下载离线专家复审 ZIP', archive, f'expert_review_{batch}.zip',
                               'application/zip')
        return

    mode = st.selectbox('审核状态', ('待审核', '全部', *DECISIONS), key='original_filter')
    pending = [cid for cid in group if cid not in reviews]
    filtered = [cid for cid in group if mode == '全部' or
                reviews.get(cid, {}).get('status', '待审核') == mode]
    st.caption(f'候选 {len(group)} 张 · 待审核 {len(pending)} 张 · 当前筛选 {len(filtered)} 张')
    if not filtered:
        st.info('暂无符合筛选条件的候选图。')
        return
    cid = st.selectbox('选择候选图', filtered, format_func=lambda key:
                       f"{group[key]['year']} · {group[key]['title']} · 图 {group[key]['figure_no']}")
    row = group[cid]
    path = image_path(row)
    left, right = st.columns([3, 2])
    with left:
        if path.is_file():
            st.image(str(path), use_container_width=True)
        else:
            st.warning(f'图片文件缺失：{path}')
    with right:
        st.write(row.get('caption', ''))
        st.markdown(f"[查看论文]({row['paper_url']})")
        note = st.text_area('初审备注', reviews.get(cid, {}).get('note', ''), key=f'original_note_{cid}')
        if mode == '需重新裁剪':
            preview_key = 'original_recrop'
            if st.button('从原 PDF 自动补裁'):
                st.session_state.pop(preview_key, None)
                try:
                    st.session_state[preview_key] = (cid, recrop(row))
                except (OSError, RuntimeError, ValueError, IndexError, KeyError) as error:
                    st.error(f'自动补裁失败：{error}')
            preview = st.session_state.get(preview_key)
            if preview and preview[0] == cid:
                st.image(preview[1], caption='自动补裁预览', use_container_width=True)
                if st.button('采用补裁结果'):
                    try:
                        replace_crop(path, preview[1])
                    except OSError as error:
                        st.error(f'保存补裁失败：{error}')
                    else:
                        st.session_state.pop(preview_key, None)
                        st.session_state.pop('original_exports', None)
                        st.rerun()
        for column, decision in zip(st.columns(3), DECISIONS):
            if column.button(decision, disabled=decision == '通过' and not path.is_file(),
                             type='primary' if decision == '通过' else 'secondary'):
                core.write_jsonl(REVIEWS, dict(candidate_id=cid, status=decision, note=note))
                st.session_state.pop('original_exports', None)
                st.rerun()
