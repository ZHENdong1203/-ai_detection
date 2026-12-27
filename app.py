"""Local dataset workbench: streamlit run app.py."""
import json
import os
import subprocess
import sys
import base64
import html
import io
from urllib.parse import urlencode
from PIL import Image
import streamlit as st
import pipeline as core
from sample_text import inherited_generation, source_text, with_pdf_context, backfill_generations, present
import inspect
import importlib

# Streamlit reruns this page but can retain a previously imported pipeline module.
if 'candidate_ids' not in inspect.signature(core.generate).parameters:
    importlib.invalidate_caches()
    core=importlib.reload(core)

st.set_page_config(page_title='科研架构图数据集工作台', page_icon='◈', layout='wide')
st.markdown('''<style>.stApp{background:#f5f7fb}h1,h2,h3{color:#182a46}
[data-testid="stMetric"]{background:white;padding:18px;border-radius:12px;border:1px solid #e3e8f0}
.block-container{max-width:1400px;padding-top:2rem}</style>''', unsafe_allow_html=True)
st.title('科研架构图 · 数据集工作台')
st.caption('论文采集 → 架构图候选提取 → 审核原图 → 每批最多 10 张原图 → 自由选择其中 1–10 张生成 AI 图 → 数据集导出')


def records():
    return (core.unique_rows(core.MANIFEST,'paper_id'),
            core.unique_rows(core.CANDIDATES,'candidate_id'),
            core.unique_rows(core.REVIEWS,'candidate_id'),
            core.read_jsonl(core.GENERATIONS))


def show_image(path, **kwargs):
    file=core.ROOT/path
    if file.is_file():st.image(str(file),use_container_width=True,**kwargs)
    else:st.warning('图片文件不存在：'+str(path))


@st.dialog('图片详情', width='large')
def image_details(selected, key):
    row=selected['row'];cid=row['candidate_id']
    st.divider();st.subheader('图片详情 · '+row['title'])
    generation=selected.get('generation')
    if generation:
        original,generated=st.columns(2)
        with original:
            st.markdown('**论文原图**')
            show_image(row['image_path'])
        with generated:
            st.markdown('**AI 生成图**')
            show_image(selected['path'])
    else:
        show_image(selected['path'],caption='论文原图')
    status=reviews.get(cid,{}).get('approved')
    st.write(f"{row['venue']} {row['year']} · 第 {row['page']} 页 · 图 {row['figure_no']} · 审核："+('已通过' if status is True else '已拒绝' if status is False else '待审核'))
    st.markdown(f"[查看原论文]({row['paper_url']})")
    st.markdown('**Caption · 图注**');st.write(row.get('caption',''))
    st.markdown('**Figure Context · 图对应的正文引用**');st.write(row.get('figure_context') or '未提取到明确引用')
    st.markdown('**Nearby Context · 引用附近上下文**');st.write(row.get('nearby_context') or '暂无')
    with st.expander('Method Context · 方法章节补充内容'):
        st.write(row.get('method_section_context') or row.get('method_context') or '暂无')
    st.write('审核备注：',reviews.get(cid,{}).get('note',''))
    if generation:
        st.write('模型：',generation['model'],'生成时间：',generation.get('generated_at_utc','未记录'))
        with st.expander('生成 Prompt'):st.write(generation.get('prompt',''))
    if row['year'] <= 2023:
        comparison_panel(row, key+'_detail')
    metadata={**row,**source_text(with_pdf_context(row,papers,core.ROOT))}
    if generation:metadata['generation']=inherited_generation(with_pdf_context(row,papers,core.ROOT),generation)
    st.download_button('下载此图片的元数据',json.dumps(metadata,ensure_ascii=False,indent=2),cid+'.json','application/json',key=key+'_metadata')


def dataset_gallery(items, key):
    st.caption(f'共 {len(items)} 张原始架构图。点击缩略图或“查看详情”查看对应的 12 张 AI 图、Caption、Context 和 Prompt。')
    if not items:
        st.info('暂无已审核采纳的原始架构图。请先在 AI 图入口审核并采纳原图。')
        return
    if st.query_params.get('gallery')==key:
        linked=next((item for item in items if item['id']==st.query_params.get('image')),None)
        st.query_params.clear()
        if linked:image_details(linked,key)
    search=st.text_input('搜索标题、图注或会议',key=key+'_search')
    filtered=[item for item in items if search.casefold() in ' '.join(str(item['row'].get(k,'')) for k in ('title','caption','venue')).casefold()]
    st.caption(f'筛选结果：{len(filtered)} 张')
    for offset in range(0,len(filtered),4):
        for col,item in zip(st.columns(4),filtered[offset:offset+4]):
            with col:
                row=item['row']; file=core.ROOT/item['path']
                if file.is_file():
                    with Image.open(file) as source:
                        source.thumbnail((600,360))
                        buffer=io.BytesIO();source.convert('RGB').save(buffer,format='JPEG')
                    encoded=base64.b64encode(buffer.getvalue()).decode()
                    query=urlencode({'gallery':key,'image':item['id']})
                    st.markdown(f'<a href="?{html.escape(query)}" target="_self"><img src="data:image/jpeg;base64,{encoded}" style="width:100%;height:170px;object-fit:contain;background:white;border-radius:8px" alt="查看图片详情"></a>',unsafe_allow_html=True)
                else:st.warning('图片文件缺失')
                st.caption(f"{row['year']} · {row['venue']} · 图 {row['figure_no']}")
                st.write(row['title'])
                if st.button('查看详情',key=key+'_'+item['id']):
                    image_details(item,key)


def latest_generation_map(candidate_id):
    """Latest successful existing image for each provider/mode combination."""
    from generation_engine import PROVIDERS, MODES
    result = {}
    for g in generations:
        if g.get('candidate_id') != candidate_id or g.get('status') != 'ok':
            continue
        provider = g.get('provider', g.get('model'))
        mode = g.get('mode', 'legacy')
        path = g.get('generated_path')
        if provider in PROVIDERS and mode in MODES and path and (core.ROOT / path).is_file():
            result[(provider, mode)] = g
    return result


def comparison_panel(row, key):
    """Original figure plus all 3 x 4 generated outputs and their prompts."""
    from generation_engine import PROVIDERS, MODES
    cid = row['candidate_id']
    found = latest_generation_map(cid)
    source_row=with_pdf_context(row,papers,core.ROOT)
    found={k:inherited_generation(source_row,g) for k,g in found.items()}
    st.markdown('### 原图与 12 组 AI 生图对比')
    st.caption(f'已生成 {len(found)}/12 组。未生成的组合会显示占位提示；每组可查看 Prompt 和下载图片。')
    with st.container(border=True):
        a, b = st.columns([1, 2])
        with a:
            st.markdown('**论文原图**')
            show_image(row['image_path'])
        with b:
            st.markdown('**Caption**')
            st.write(row.get('caption') or '暂无')
            with st.expander('Context · 论文方法上下文', expanded=True):
                st.write(source_text(source_row)['context'] or '暂无')
            st.caption(f"{row.get('venue','')} · {row.get('year','')} · Figure {row.get('figure_no','')}")
    labels = {'gpt':'GPT', 'qwen':'Qwen', 'volcengine':'火山引擎 Seedream'}
    for provider in PROVIDERS:
        st.markdown(f"#### {labels.get(provider, provider)}")
        cols = st.columns(4)
        for i, (mode, description) in enumerate(MODES.items()):
            g = found.get((provider, mode))
            with cols[i]:
                with st.container(border=True):
                    st.markdown(f'**模式 {i+1}**')
                    st.caption(('有原图' if mode.startswith('image_') else '无原图') + ' · ' + ('精细 Prompt' if mode.endswith('detailed') else '基础 Prompt'))
                    if not g:
                        st.info('尚未生成')
                        continue
                    show_image(g['generated_path'])
                    with st.expander('Caption / Context'):
                        st.write(g.get('caption') or '原论文 Caption 缺失')
                        st.write(g.get('context') or '原论文 Context 缺失')
                    with st.expander('查看完整 Prompt'):
                        st.code(g.get('prompt') or '未记录 Prompt', language=None)
                        if g.get('granularity'):
                            st.caption('粒度参数：' + json.dumps(g['granularity'], ensure_ascii=False))
                    path = core.ROOT / g['generated_path']
                    st.download_button('下载图片元数据 JSON', json.dumps(g,ensure_ascii=False,indent=2),
                                       file_name=path.stem+'.json',mime='application/json',
                                       key=f'{key}_{cid}_{provider}_{mode}_metadata',use_container_width=True)
                    st.download_button('下载图片', path.read_bytes(), file_name=path.name,
                                       mime='image/png', key=f'{key}_{cid}_{provider}_{mode}_png',
                                       use_container_width=True)
    bundle = {'candidate':row, 'generations':[found[k] for k in found]}
    st.download_button('下载原图及全部生成记录 JSON', json.dumps(bundle, ensure_ascii=False, indent=2),
                       file_name=f'{cid}_comparison.json', mime='application/json', key=f'{key}_{cid}_json')


def run_job(args):
    with st.status('任务执行中，请等待完成…', expanded=True) as status:
        log = st.empty()
        lines = []
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
        process = subprocess.Popen([sys.executable, '-u', str(core.ROOT/'entrypoints.py'), *args],
                                   cwd=core.ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in process.stdout:
            lines.append(line.rstrip())
            log.code('\n'.join(lines[-60:]), language=None)
        code = process.wait()
        status.update(label='任务完成，请点击刷新数据查看结果' if code == 0 else '任务失败，请查看上方日志',
                      state='complete' if code == 0 else 'error')


papers, candidates, reviews, generations = records()
page = st.sidebar.radio('工作区', ['数据概览', 'AI 图入口 · 2023 年及以前', '论文原图入口 · 2024–2025', 'AI 图检测 Benchmark'])
st.sidebar.caption('AI 图入口处理 2023 年及以前的论文，论文原图入口独立处理 2024–2025 年论文。原图用于 AI 生成参考，不自动认定为人工绘制。')
if st.sidebar.button('刷新数据', use_container_width=True):
    st.rerun()

if page == '论文原图入口 · 2024–2025':
    from originals.ui import render_page
    render_page()
elif page == 'AI 图检测 Benchmark':
    from detection.ui import render as render_detection
    render_detection()
elif page == '数据概览':
    st.subheader('数据集概览 · 2023 年及以前')
    eligible_papers={pid:r for pid,r in papers.items() if int(r.get('year',9999)) <= 2023}
    eligible_candidates={cid:r for cid,r in candidates.items() if int(r.get('year',9999)) <= 2023}
    approved_candidates={cid:r for cid,r in eligible_candidates.items() if reviews.get(cid,{}).get('approved') is True}
    successful={}
    for g in generations:
        cid=g.get('candidate_id')
        if cid not in eligible_candidates or g.get('status')!='ok':continue
        path=g.get('generated_path')
        if not path or not (core.ROOT/path).is_file():continue
        successful[(cid,g.get('provider',g.get('model','unknown')),g.get('mode','legacy'))]=g
    cols=st.columns(2)
    cols[0].metric('审核通过原图',len(approved_candidates))
    cols[1].metric('AI 生成图片',len(successful))
    st.caption('统计仅包含 2023 年及以前的论文。AI 图片按候选图 × 模型 × 模式去重，并检查本地文件存在。')
    years=sorted({int(p['year']) for p in eligible_papers.values()} | {int(c['year']) for c in eligible_candidates.values()})
    table=[]
    for year in years:
        year_papers={pid for pid,p in eligible_papers.items() if int(p['year'])==year}
        ids={cid for cid,c in eligible_candidates.items() if int(c['year'])==year}
        table.append({'年份':year,'来源论文数':len(year_papers),'架构图候选':len(ids),
                      '审核通过原图':len(ids & approved_candidates.keys()),
                      'AI生成图片':sum(cid in ids for cid,provider,mode in successful)})
    st.dataframe(table,hide_index=True,use_container_width=True)
    if table:st.bar_chart({str(row['年份']):row['AI生成图片'] for row in table})
    st.download_button('下载统计 JSON',json.dumps(table,ensure_ascii=False,indent=2),'statistics.json','application/json')
    st.caption('历史 AI 生图文本可从对应原论文继承。不会重新生成图片。更新前请停止其他生成任务。')
    if st.button('补齐历史 AI 生成记录的 Caption / Context'):
        try:
            report=backfill_generations(core.ROOT)
            st.success(f"已更新 {report['updated']} 条生成记录；文本完整 {report['complete']}/{report['total']}，仍缺失 {report['missing']}。")
            st.caption(f"已写入 {report['sidecars_written']} 个图片元数据 JSON。")
            if report['sidecar_errors']:st.dataframe(report['sidecar_errors'],use_container_width=True)
            if report['backup']: st.caption('原记录备份：'+report['backup'])
        except Exception as exc:st.error(str(exc))
    if st.button('导出已审核数据集'):
        from entrypoints import export_groups
        export_groups()
        st.success('已导出至 data 目录')
    export_path=core.DATA/'ai_through2023.jsonl'
    if export_path.exists():st.download_button('下载 AI 数据集 JSONL',export_path.read_bytes(),'ai_through2023.jsonl')
    st.divider()
    st.subheader('数据集预览 · 原始架构图')
    st.caption('这里只展示审核采纳的论文原图。点击任意原图进入详情，查看 Caption、Context、全部 12 张 AI 图及每张图的完整 Prompt。')
    original_items = [
        dict(id=cid, row=row, path=row['image_path'])
        for cid, row in approved_candidates.items()
    ]
    dataset_gallery(original_items, 'original_dataset')

else:
    years=[2021,2022,2023]
    entry='ai'
    st.subheader('论文图提取与 AI 生成 · 2023 年及以前')
    stage=st.radio('操作步骤',['① 采集与提取','② 图像审核与生成'],horizontal=True)
    if stage=='① 采集与提取':
        a,b,c=st.columns(3)
        conferences=a.multiselect('会议来源',['ICLR','CVPR','ICML'],default=['ICLR','CVPR','ICML'])
        limit=b.number_input('每个会议每年新增架构图候选论文目标',1,10000,20)
        dpi=c.selectbox('提取清晰度 DPI',[150,200,300],index=1)
        sources={'ICLR':'iclr-web','CVPR':'cvf','ICML':'icml-web'}
        st.caption(f'当前计划：{len(conferences)} 个会议 × {len(years)} 年 × {limit} 篇，最多新增 {len(conferences)*len(years)*limit} 篇论文。')
        st.caption('采集限定在 2021–2023 年；提取按钮会重新检查本地 PDF 并刷新 Context。')
        st.info('采集时先检查 PDF 图注与图形区域，仅有架构图证据的论文计入目标。筛选会漏掉部分论文，不保证候选正确；可能需下载检查远多于目标数量的论文。旧论文保留，新规则仅用于新增采集。')
        if st.button('采集论文',type='primary',disabled=not conferences):
            for conference in conferences:
                st.write(f'正在采集 {conference}')
                run_job([entry,'crawl','--source',sources[conference],'--limit',str(limit)])
        if st.button('从已下载论文提取架构图候选'):
            run_job([entry,'extract','--dpi',str(dpi)])
    group={k:v for k,v in candidates.items() if v['year'] <= 2023}
    if stage=='② 图像审核与生成':
        mode=st.selectbox('审核状态',['待审核','全部','已通过','已拒绝'])
        filtered={k:v for k,v in group.items() if mode=='全部' or (mode=='待审核' and k not in reviews) or
                  (mode=='已通过' and reviews.get(k,{}).get('approved') is True) or
                  (mode=='已拒绝' and reviews.get(k,{}).get('approved') is False)}
        st.caption(f'当前组 {len(group)} 张候选，筛选后 {len(filtered)} 张。仅批准完整、内容准确的架构图。')
        from generation_engine import MODES, PROVIDERS
        combinations=[(provider,mode_key) for provider in PROVIDERS for mode_key in MODES]
        # Only approved originals with at least one missing output enter the next batch.
        approved_pending=[]
        for item_id,item in group.items():
            if reviews.get(item_id,{}).get('approved') is True:
                existing=latest_generation_map(item_id)
                if any(combo not in existing for combo in combinations):
                    approved_pending.append(item_id)
        # Stable queue order, independent of the review filter or current selection.
        approved_pending.sort(key=lambda item_id:(str(group[item_id].get('year','')),str(group[item_id].get('paper_id','')),str(item_id)))
        batch_ids=approved_pending[:10]
        st.markdown('#### 批量生成队列')
        st.caption('每批最多显示 10 张已采纳、尚有生成任务的原图。可以自由勾选其中任意 1–10 张；只补生成未成功的模型 × 模式组合。')
        st.metric('待生成的已采纳原图',len(approved_pending))
        st.write(f'当前批次：{len(batch_ids)} 张原图（无需凑满 10 张即可生成）')
        if batch_ids:
            # Use candidate IDs as stable selection values so that titles can repeat.
            # Clear selections from previous batches when the queue advances.
            selection_key='generation_selected_originals'
            if selection_key not in st.session_state:
                st.session_state[selection_key]=list(batch_ids)
            else:
                st.session_state[selection_key]=[cid for cid in st.session_state[selection_key] if cid in batch_ids]
            selected_ids=st.multiselect(
                '勾选本批需要生成 AI 图的原图（可多选）',
                options=batch_ids,
                format_func=lambda cid: (
                    f"{group[cid].get('year')} · {group[cid].get('title')} · "
                    f"Figure {group[cid].get('figure_no')} "
                    f"（已完成 {len(latest_generation_map(cid))}/12）"
                ),
                key=selection_key,
            )
            remaining=sum(len(combinations)-len(latest_generation_map(cid)) for cid in selected_ids)
            st.info(f'已选择 {len(selected_ids)}/{len(batch_ids)} 张原图；预计执行 {remaining} 个缺失生图任务。')
            with st.expander('查看本批原图与生成进度',expanded=False):
                for n,item_id in enumerate(batch_ids,1):
                    item=group[item_id]
                    selected_marker='☑' if item_id in selected_ids else '☐'
                    st.write(f"{selected_marker} {n}. {item.get('year')} · {item.get('title')} · Figure {item.get('figure_no')}（已完成 {len(latest_generation_map(item_id))}/12）")
            if st.button(
                f'为选中的 {len(selected_ids)} 张原图生成 AI 图（{remaining} 个任务）',
                type='primary',disabled=not selected_ids or remaining==0,key='run_batch_selected'
            ):
                st.session_state['generation_batch_ids']=list(selected_ids)
                st.rerun()
        else:
            st.info('当前没有待补生成的已采纳原图；可以继续审核采纳新的原图。')
        pending_run=st.session_state.get('generation_batch_ids')
        if pending_run:
            # A batch is a snapshot of ten candidate IDs; later review changes must not add new jobs.
            jobs=[]
            for item_id in pending_run:
                if reviews.get(item_id,{}).get('approved') is not True:
                    continue
                existing=latest_generation_map(item_id)
                jobs.extend((item_id,provider,mode_key) for provider,mode_key in combinations
                            if (provider,mode_key) not in existing)
            st.info(f'开始处理选中的 {len(pending_run)} 张原图，剩余 {len(jobs)} 个生图任务。')
            bar=st.progress(0)
            status=st.empty()
            failures=[]
            for index,(item_id,provider,mode_key) in enumerate(jobs,1):
                status.write(f'正在生成 {index}/{len(jobs)}：{item_id} / {provider} / {mode_key}')
                try:
                    core.generate(1,provider,0,candidate_ids=[item_id],mode=mode_key,force=False)
                    records_now=core.read_jsonl(core.GENERATIONS)
                    latest=next((g for g in reversed(records_now)
                                 if g.get('candidate_id')==item_id
                                 and g.get('provider',g.get('model'))==provider
                                 and g.get('mode')==mode_key),None)
                    if not latest or latest.get('status')!='ok' or not (core.ROOT/latest.get('generated_path','')).is_file():
                        failures.append(f'{item_id} / {provider} / {mode_key}: '+str((latest or {}).get('error','未生成有效文件')))
                except Exception as error:
                    failures.append(f'{item_id} / {provider} / {mode_key}: {error}')
                bar.progress(index/len(jobs))
            st.session_state.pop('generation_batch_ids',None)
            if failures:
                st.warning(f'本批处理完成，有 {len(failures)} 个任务失败；成功结果已保存。修复问题后可再次处理未完成原图。')
                with st.expander('失败详情'):
                    for message in failures:st.error(message)
            else:
                st.success('本批生图任务完成，结果已保存。')
            status.empty()
            if st.button('刷新批次和预览',key='refresh_batch'):st.rerun()
        if filtered:
            cid=st.selectbox('选择候选图进行审核',list(filtered),format_func=lambda k:f"{filtered[k]['year']} · {filtered[k]['title']} · 图 {filtered[k]['figure_no']}")
            row=filtered[cid]
            st.markdown('#### 审核论文原始架构图')
            original,details=st.columns([3,2])
            with original:show_image(row['image_path'])
            with details:
                st.write('**Caption**')
                st.write(row.get('caption',''))
                with st.expander('Figure Context / Method Context'):
                    st.write(row.get('figure_context') or row.get('method_context') or '未提取到 Context')
                if row.get('paper_url'):st.markdown(f"[查看论文]({row['paper_url']})")
                note=st.text_area('审核备注',value=reviews.get(cid,{}).get('note',''),key='review_note_'+cid)
                approved_before=reviews.get(cid,{}).get('approved') is True
                st.write('审核状态：'+('已采纳' if approved_before else '已拒绝' if reviews.get(cid,{}).get('approved') is False else '待审核'))
                yes,no=st.columns(2)
                accept_clicked=yes.button('采纳原图（加入批量队列）',type='primary',key='accept_'+cid)
                reject_clicked=no.button('拒绝原图',key='reject_'+cid)
            if reject_clicked:
                core.write_jsonl(core.REVIEWS,dict(candidate_id=cid,approved=False,note=note))
                st.rerun()
            if accept_clicked:
                core.write_jsonl(core.REVIEWS,dict(candidate_id=cid,approved=True,note=note))
                st.rerun()
            st.divider()
            st.markdown('#### 当前原图的 12 图生成结果预览')
            comparison_panel(row,'review')
            st.caption('采纳原图后，可在上方批次中自由勾选需要生成的原图，无需等待凑满 10 张。')
        else:st.info('暂无符合条件的候选图，请先提取或切换筛选。')
