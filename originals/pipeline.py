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

PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT/'data'
DATA=ROOT/'original_2024_2025'

def asset(value):
    parts=Path(value.replace(chr(92),'/')).parts
    if len(parts)<2 or parts[0] not in ('data', DATA.name) or '..' in parts:
        raise ValueError('非法数据路径')
    return DATA.joinpath(*parts[1:])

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
    DATA.mkdir(parents=True,exist_ok=True)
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
                    row={'paper_id':paper_id,'venue':'CVPR','year':year,'title':title,'paper_url':page_url,'pdf_url':pdf_link,'pdf_path':str(out.relative_to(ROOT)),'source_label':'high_confidence_human' if year<=2022 else 'unverified_original'}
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
    existing=unique_rows(CANDIDATES,'candidate_id')
    papers=read_jsonl(MANIFEST)
    if years is not None:papers=[p for p in papers if p['year'] in years]
    if max_papers:papers=papers[:max_papers]
    for paper in tqdm(papers,desc='Extracting'):
        try:doc=fitz.open(asset(paper['pdf_path']))
        except Exception as e:print('Bad PDF:',e);continue
        fulltext='\n'.join(p.get_text(sort=True) for p in doc)
        # Context is automatically extracted text, not guaranteed to be exact Method section.
        method_match=re.search(r'(?im)^\s*(?:3|4)?\.?\s*(?:proposed method|methodology|method|approach|our approach)\s*$',fulltext)
        context=fulltext[method_match.end():method_match.end()+8500] if method_match else fulltext[:8500]
        for page_no,page in enumerate(doc):
            for c in get_captions(page):
                cap=c['caption'].lower()
                score=int(architecture_caption(cap))
                if not score:continue
                cid=f"{paper['paper_id']}_f{c['figure_no']}_p{page_no+1}"
                if cid in existing:continue
                crop=crop_above_caption(page,c['bbox'])
                if crop.width<80 or crop.height<40:continue
                pix=page.get_pixmap(matrix=fitz.Matrix(dpi/72,dpi/72),clip=crop,alpha=False)
                path=DATA/'candidates'/f'{cid}.png';path.parent.mkdir(parents=True,exist_ok=True);pix.save(str(path))
                row={'candidate_id':cid,'paper_id':paper['paper_id'],'venue':paper['venue'],'year':paper['year'],'title':paper['title'],'paper_url':paper['paper_url'],'pdf_path':paper['pdf_path'],'page':page_no+1,'figure_no':c['figure_no'],'caption':c['caption'],'method_context':context,'image_path':str(path.relative_to(ROOT)),'crop_rect':list(crop),'score':score,'source_label':paper['source_label']}
                write_jsonl(CANDIDATES,row);existing[cid]=row
        doc.close()
    print('Candidates:',len(existing),'Review with: streamlit run app.py')

