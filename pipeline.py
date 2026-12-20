"""CVF paper -> figure candidates -> human review -> AI redraw -> paired dataset.
Usage: python pipeline.py crawl --years 2021 2022 2023 --limit 20
       python pipeline.py extract
       streamlit run app.py
       python pipeline.py generate --limit 5
       python pipeline.py export
"""
from __future__ import annotations
import argparse, base64, csv, hashlib, io, json, os, re, time
import unicodedata
from pathlib import Path
from urllib.parse import urljoin
import pymupdf as fitz
import requests
from bs4 import BeautifulSoup
from PIL import Image
from tqdm import tqdm

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
MANIFEST=DATA/'papers.jsonl'
CANDIDATES=DATA/'candidates.jsonl'
REVIEWS=DATA/'reviews.jsonl'
GENERATIONS=DATA/'generations.jsonl'
HEADERS={'User-Agent':'AcademicResearchDatasetBuilder/0.1 (respectful research crawler)'}
ARCH_TERMS=['architecture','framework','overview','pipeline','network structure','model structure','proposed method','our method','system overview','workflow','encoder','decoder','block diagram']
NEG_TERMS=['confusion matrix','qualitative results','quantitative results','precision-recall','roc curve','visualization results','sample images']

def write_jsonl(path, row):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')

def read_jsonl(path):
    if not path.exists():return []
    with path.open(encoding='utf-8') as f:return [json.loads(s) for s in f if s.strip()]

def unique_rows(path,key):
    d={}
    for r in read_jsonl(path):d[r[key]]=r
    return d

def get(url,session,retries=4):
    for i in range(retries):
        try:
            r=session.get(url,timeout=45,headers=HEADERS)
            if r.status_code in (429,500,502,503,504):raise requests.HTTPError(str(r.status_code))
            r.raise_for_status();return r
        except (requests.RequestException,TimeoutError):
            if i==retries-1:raise
            time.sleep(2**i+1)

def crawl(years,limit,delay):
    DATA.mkdir(exist_ok=True)
    seen=unique_rows(MANIFEST,'paper_id')
    with requests.Session() as s:
        for year in years:
            # CVF pages expose paper links under html/ and PDF links under papers/.
            index=f'https://openaccess.thecvf.com/CVPR{year}'
            try:html=get(index,s).text
            except Exception as e:print('Index error:',index,e);continue
            soup=BeautifulSoup(html,'html.parser')
            links=[]
            for a in soup.find_all('a',href=True):
                href=urljoin(index,a['href'])
                if re.search(rf'/content/CVPR{year}/html/[^/]+\.html$',href):links.append(href)
            links=list(dict.fromkeys(links))
            links.sort(key=lambda u:-paper_priority(u.replace('_',' ')))
            print(year,'paper pages:',len(links))
            count=0
            for page_url in tqdm(links,desc=str(year)):
                if limit and count>=limit:break
                paper_id=hashlib.sha1(page_url.encode()).hexdigest()[:16]
                if paper_id in seen:continue
                try:
                    page=BeautifulSoup(get(page_url,s).text,'html.parser')
                    title_el=page.select_one('#papertitle')
                    title=title_el.get_text(' ',strip=True) if title_el else page.title.get_text(' ',strip=True) if page.title else ''
                    pdf_link=None
                    for a in page.find_all('a',href=True):
                        if a.get_text(' ',strip=True).lower()=='pdf' or re.search(r'\.pdf$',a['href'],re.I):
                            pdf_link=urljoin(page_url,a['href']);break
                    if not pdf_link:continue
                    out=DATA/'pdfs'/str(year)/f'{paper_id}.pdf';out.parent.mkdir(parents=True,exist_ok=True)
                    if not out.exists():
                        pdf=get(pdf_link,s).content
                        if not pdf.startswith(b'%PDF'):raise ValueError('Not PDF')
                        out.write_bytes(pdf)
                    screening=screen_architecture_pdf(out)
                    if not screening['eligible']:
                        print('Skipped: no architecture evidence:',title)
                        time.sleep(delay)
                        continue
                    row={'paper_id':paper_id,'venue':'CVPR','year':year,'title':title,'paper_url':page_url,'pdf_url':pdf_link,'pdf_path':str(out.relative_to(ROOT)),'source_label':'high_confidence_human' if year<=2023 else 'unverified_original'}
                    row['architecture_screening']=screening
                    write_jsonl(MANIFEST,row);seen[paper_id]=row;count+=1
                    time.sleep(delay)
                except Exception as e:print('Failed',page_url,str(e)[:160])

def clean_text(s):return re.sub(r'\s+',' ',s).strip()

def get_captions(page):
    # Returns candidate caption lines and their bounding rectangles.
    lines=[]
    for block in page.get_text('dict')['blocks']:
        if 'lines' not in block:continue
        for line in block['lines']:
            txt=clean_text(''.join(span['text'] for span in line['spans']))
            if txt:lines.append((fitz.Rect(line['bbox']),txt))
    captions=[]
    for i,(rect,txt) in enumerate(lines):
        m=re.match(r'^(?:Fig(?:ure)?\.?)[ \t]*(\d+)\s*[:.–-]\s+(.+)',txt,re.I)
        if not m:continue
        parts=[txt]
        # Continue adjacent caption lines, stop at vertical gap, new heading, or next figure.
        last=rect
        for nr,nt in lines[i+1:i+7]:
            if nr.y0-last.y1>13 or nr.y0<last.y0-2 or abs(nr.x0-rect.x0)>55:break
            if re.match(r'^(?:Fig(?:ure)?\.?\s*\d+|\d+\.\s+[A-Z])',nt,re.I):break
            parts.append(nt);last=nr
        captions.append({'figure_no':int(m.group(1)),'caption':clean_text(' '.join(parts)),'bbox':[rect.x0,rect.y0,max(rect.x1,last.x1),last.y1]})
    return captions

def crop_above_caption(page,bbox):
    # Heuristic: caption often below figure; crop column area above caption.
    r=fitz.Rect(bbox);p=page.rect
    mid=p.width/2
    if r.x0<mid-25 and r.x1<mid+15:
        x0,x1=25,mid+8
    elif r.x0>=mid-25:
        x0,x1=mid-8,p.width-25
    else:x0,x1=25,p.width-25
    # Locate graphic components rather than clipping an arbitrary height of body text.
    region=fitz.Rect(x0,35,x1,r.y0-3)
    objects=[fitz.Rect(d['rect']) for d in page.get_drawings()]
    objects += [fitz.Rect(b['bbox']) for b in page.get_text('dict')['blocks'] if b.get('type')==1]
    objects=[b for b in objects if b.y1<=region.y1 and b.y0>=region.y0 and b.x0>=x0-3 and b.x1<=x1+3 and b.width>2 and b.height>2]
    if not objects:return fitz.Rect()
    bottom=max(b.y1 for b in objects)
    if r.y0-bottom>65:return fitz.Rect()
    selected=[b for b in objects if b.y1>=bottom-16]
    changed=True
    while changed:
        top=min(b.y0 for b in selected)
        extra=[b for b in objects if b not in selected and b.y1>=top-22]
        changed=bool(extra);selected.extend(extra)
    bounds=fitz.Rect(selected[0])
    for b in selected[1:]:bounds|=b
    return fitz.Rect(max(x0,bounds.x0-6),max(35,bounds.y0-6),min(x1,bounds.x1+6),min(r.y0-3,bounds.y1+6)) & p

def architecture_caption(caption):
    text=unicodedata.normalize('NFKC',caption).lower()
    positive=r'\b(architecture|framework|pipeline|workflow|block diagram|network structure|model structure|system overview|overview of (?:our|the proposed|the framework|the model|the architecture))\b'
    negative=r'\b(curves?|accuracy|convergence|ablation|trade.off|histogram|boxplot|scatter|quantitative|qualitative comparison|performance comparison|error bars?|training loss)\b'
    return bool(re.search(positive,text)) and not re.search(negative,text)


def paper_priority(title):
    """Rank likely model/system papers first, without excluding other subjects."""
    return len(re.findall(r'\b(network|transformer|architecture|framework|encoder|decoder|segmentation|detection|generation|model)\b',title.lower()))


def screen_architecture_pdf(path):
    """Conservative local screening; evidence is a candidate, not human verification."""
    cache=DATA/'architecture_screening.jsonl'
    signature=f"v1:{path.name}:{path.stat().st_size}:{path.stat().st_mtime_ns}"
    cached=unique_rows(cache,'signature').get(signature)
    if cached:return cached
    evidence=[]
    with fitz.open(path) as doc:
        for number,page in enumerate(doc):
            for caption in get_captions(page):
                if not architecture_caption(caption['caption']):continue
                crop=crop_above_caption(page,caption['bbox'])
                if crop.width>=80 and crop.height>=40:
                    evidence.append(dict(page=number+1,figure_no=caption['figure_no'],caption=caption['caption'],crop_rect=list(crop)))
    result=dict(signature=signature,eligible=bool(evidence),evidence=evidence,method='local_caption_and_graphics_v1')
    write_jsonl(cache,result)
    return result

def extract(max_papers=0,dpi=200,years=None):
    """Existing button: extract new figures AND refresh context of existing candidates."""
    from figure_context import extract_context
    existing=unique_rows(CANDIDATES,'candidate_id')
    papers=read_jsonl(MANIFEST)
    if years is not None:papers=[p for p in papers if p['year'] in years]
    if max_papers:papers=papers[:max_papers]
    created=updated=0
    for paper in tqdm(papers,desc='Extracting figures and refreshing context'):
        try:doc=fitz.open(ROOT/paper['pdf_path'])
        except Exception as e:print('Bad PDF:',paper.get('pdf_path'),e);continue
        try:
            # Update previously extracted candidates even if figure detection rules changed.
            prior=[r for r in existing.values() if r.get('paper_id')==paper['paper_id']]
            cache={}
            def context_for(number,caption):
                key=(int(number),caption)
                if key not in cache:cache[key]=extract_context(doc,int(number),caption)
                return cache[key]
            for old in prior:
                try:
                    fields=context_for(old['figure_no'],old.get('caption',''))
                    if any(old.get(k)!=v for k,v in fields.items()):
                        new={**old,**fields}
                        write_jsonl(CANDIDATES,new);existing[old['candidate_id']]=new;updated+=1
                except Exception as e:print('Context refresh failed:',old['candidate_id'],e)
            for page_no,page in enumerate(doc):
                for c in get_captions(page):
                    if not architecture_caption(c['caption']):continue
                    cid=f"{paper['paper_id']}_f{c['figure_no']}_p{page_no+1}"
                    if cid in existing:continue
                    crop=crop_above_caption(page,c['bbox'])
                    if crop.width<80 or crop.height<40:continue
                    pix=page.get_pixmap(matrix=fitz.Matrix(dpi/72,dpi/72),clip=crop,alpha=False)
                    path=DATA/'candidates'/f'{cid}.png';path.parent.mkdir(parents=True,exist_ok=True);pix.save(str(path))
                    row={'candidate_id':cid,'paper_id':paper['paper_id'],'venue':paper['venue'],'year':paper['year'],'title':paper['title'],'paper_url':paper['paper_url'],'pdf_path':paper['pdf_path'],'page':page_no+1,'figure_no':c['figure_no'],'caption':c['caption'],'image_path':str(path.relative_to(ROOT)),'crop_rect':list(crop),'score':1,'source_label':paper['source_label']}
                    row.update(context_for(c['figure_no'],c['caption']))
                    write_jsonl(CANDIDATES,row);existing[cid]=row;created+=1
        finally:doc.close()
    print(f'Candidates: {len(existing)}; new: {created}; contexts refreshed: {updated}')
    print('No existing image, review or generation records were deleted.')

def generation_prompt(r):
    return ("Redraw the attached scientific neural-network architecture diagram as a NEW, clean, publication-quality architecture figure. "
      "Use the original diagram as a reference for scientific meaning, not as a pixel-copy template. "
      "Preserve the exact component names, directions of data flow, inputs, outputs, and relationships. "
      "Do not invent, delete, or rename modules. Use a noticeably different but professional layout and visual style. "
      "Render legible English labels, sharp vector-like boxes and arrows, white background. "
      "No watermark, no caption, no paper title. The reference diagram and paper description may disagree: prioritize the original diagram, and do not invent missing information.\n\n"
      f"FIGURE CAPTION:\n{r['caption'][:3000]}\n\nPAPER METHOD CONTEXT:\n{r['method_context'][:10000]}")

def generate(limit,model,delay,candidate_ids=None,mode='image_basic',granularity=None,force=False):
    from dotenv import load_dotenv
    from generation_engine import MODES, PROVIDERS, make_prompt, render
    from sample_text import with_pdf_context, inherited_generation, source_text, write_image_metadata
    from datetime import datetime, timezone
    load_dotenv(ROOT/'.env',encoding='utf-8-sig')
    if model not in PROVIDERS: raise ValueError('Model provider must be gpt, qwen, or volcengine')
    if mode not in MODES: raise ValueError('Invalid generation mode')
    rows=unique_rows(CANDIDATES,'candidate_id')
    papers=unique_rows(MANIFEST,'paper_id')
    approved={k:v for k,v in unique_rows(REVIEWS,'candidate_id').items() if v.get('approved') is True}
    done={(g['candidate_id'],g.get('provider',g.get('model')),g.get('mode','legacy')) for g in read_jsonl(GENERATIONS) if g.get('status')=='ok'}
    ids=candidate_ids if candidate_ids is not None else list(approved)
    todo=[rows[k] for k in ids if k in rows and rows[k]['year'] <= 2023 and (force or (k,model,mode) not in done)]
    if limit: todo=todo[:limit]
    for r in tqdm(todo,desc='Generating'):
        r=with_pdf_context(r,papers,ROOT)
        cid=r['candidate_id'];prompt='';timestamp=datetime.now(timezone.utc).isoformat()
        try:
            text=source_text(r)
            prompt=make_prompt({**r,**text,'method_context':text['context']},ROOT/r['image_path'],mode,granularity)
            raw,actual_model=render(model,prompt)
            output=DATA/'generated'/model/mode/f'{cid}_{int(time.time()*1000)}.png'
            output.parent.mkdir(parents=True,exist_ok=True)
            Image.open(io.BytesIO(raw)).convert('RGB').save(output)
            record=inherited_generation(r,{'candidate_id':cid,'model':actual_model,'provider':model,'mode':mode,'input_mode':'text_only_generation','prompt':prompt,'granularity':granularity,'generated_path':str(output.relative_to(ROOT)),'status':'ok','generated_at_utc':timestamp})
            write_jsonl(GENERATIONS,record)
            try:write_image_metadata(record,ROOT)
            except (OSError,ValueError) as exc:print('Image metadata sidecar failed:',cid,exc)
        except Exception as e:
            write_jsonl(GENERATIONS,{'candidate_id':cid,'model':model,'provider':model,'mode':mode,'prompt':prompt,'status':'error','error':str(e)[:1500],'generated_at_utc':timestamp})
            print('Generation failed:',cid,str(e)[:300])
        time.sleep(delay)

def export():
    from sample_text import source_text, with_pdf_context
    papers=unique_rows(MANIFEST,'paper_id')
    candidates=unique_rows(CANDIDATES,'candidate_id');reviews=unique_rows(REVIEWS,'candidate_id')
    out=DATA/'dataset.jsonl';n=0
    with out.open('w',encoding='utf-8') as f:
        for g in read_jsonl(GENERATIONS):
            cid=g['candidate_id']
            if g.get('status')!='ok' or not reviews.get(cid,{}).get('approved') or cid not in candidates:continue
            c=with_pdf_context(candidates[cid],papers,ROOT)
            text=source_text(c)
            row={'pair_id':f'{cid}_{g["model"]}','paper_id':c['paper_id'],'venue':c['venue'],'year':c['year'],'title':c['title'],'paper_url':c['paper_url'],'figure_no':c['figure_no'],'caption':text['caption'],'context':text['context'],'context_source':text['context_source'],'method_context':c.get('method_context',''),'original_image':c['image_path'],'original_provenance':c['source_label'],'generated_image':g['generated_path'],'generator':g['model'],'provider':g.get('provider',g['model']),'mode':g.get('mode','legacy'),'prompt':g['prompt'],'input_mode':g['input_mode'],'generated_label':1,'original_human_label':0 if c['source_label']=='high_confidence_human' else None,'review_note':reviews[cid].get('note','')}
            f.write(json.dumps(row,ensure_ascii=False)+'\n');n+=1
    print('Exported pairs:',n,'to',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('crawl');a.add_argument('--years',nargs='+',type=int,default=[2021,2022,2023]);a.add_argument('--limit',type=int,default=20);a.add_argument('--delay',type=float,default=1.5)
    a=sub.add_parser('extract');a.add_argument('--max-papers',type=int,default=0);a.add_argument('--dpi',type=int,default=200)
    a=sub.add_parser('generate');a.add_argument('--limit',type=int,default=5);a.add_argument('--model',default=os.getenv('OPENAI_IMAGE_MODEL','gpt-image-1'));a.add_argument('--delay',type=float,default=1.0);a.add_argument('--mode',default='image_basic');a.add_argument('--force',action='store_true')
    sub.add_parser('export');sub.add_parser('backfill-text');args=parser.parse_args()
    if args.cmd=='crawl':crawl(args.years,args.limit,args.delay)
    elif args.cmd=='extract':extract(args.max_papers,args.dpi)
    elif args.cmd=='generate':generate(args.limit,args.model,args.delay,mode=args.mode,force=args.force)
    elif args.cmd=='export':export()
    elif args.cmd=='backfill-text':
        from sample_text import backfill_generations
        print(json.dumps(backfill_generations(ROOT),ensure_ascii=False,indent=2))
