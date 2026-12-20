"""Figure-aware PDF context extraction (no model/API calls)."""
import re
import unicodedata

REF = re.compile(r'\b(?:figures?|figs?\.)\s*(\d+)(?:\s*[-–—]\s*(\d+))?(?:\s*(?:,|and|&)\s*(\d+))?', re.I)
CAP = re.compile(r'^\s*(?:figure|fig\.)\s*\d+\s*[:.\-–]', re.I)
TERMS = re.compile(r'\b(architecture|framework|pipeline|module|network|encoder|decoder|feature|input|output|block|stage|layer|flow|component|proposed|overview|structure|branch|attention|connect)\b', re.I)
HEAD = re.compile(r'^\s*(?:\d+(?:\.\d+)*\s+)?(?:method(?:ology)?|approach|proposed method|model architecture|framework|implementation)\s*$', re.I)

def normalize(s):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', s).replace('\u00ad','')).strip()

def mentions(text, number):
    for m in REF.finditer(text):
        a=int(m.group(1)); b=int(m.group(2)) if m.group(2) else None
        if a==number or (b is not None and a<=number<=b and b-a<=20) or (m.group(3) and int(m.group(3))==number):return True
    return False

def paragraphs(doc):
    """Read blocks in each page; avoid image/caption blocks and page header/footer fragments."""
    out=[]
    for page_idx,page in enumerate(doc):
        blocks=[]
        for b in page.get_text('blocks',sort=True):
            if len(b)<5 or not isinstance(b[4],str):continue
            text=normalize(b[4]); rect=b[:4]
            if len(text)<25 or rect[1]<25 or rect[3]>page.rect.height-20:continue
            blocks.append({'text':text,'page':page_idx+1,'x':rect[0],'y':rect[1]})
        # Separate paragraphs are safer than joining unrelated columns.
        out.extend(blocks)
    return out

def extract_context(doc, number, caption='', max_chars=6500):
    blocks=paragraphs(doc)
    refs=[]
    for i,b in enumerate(blocks):
        text=b['text']
        if CAP.match(text) or not mentions(text,number):continue
        # Ignore caption-like blocks that begin with a figure label and describe the image.
        score=10 + min(5,len(TERMS.findall(text)))
        if len(text)<70:score-=2
        if re.search(r'\b(?:we|our|proposed|shown|illustrat|depict|present|consist|compris)\w*\b',text,re.I):score+=2
        refs.append((score,i,b))
    refs.sort(key=lambda x:(-x[0],x[2]['page'],x[2]['y']))
    chosen=[]; used=set(); total=0
    for score,i,b in refs:
        if i in used:continue
        if total+len(b['text'])>max_chars and chosen:continue
        chosen.append({'page':b['page'],'text':b['text'],'score':score})
        used.add(i);total+=len(b['text'])
        if total>=max_chars:break
    # Nearby is tied to best matching reference, not the figure's physical location.
    nearby=[]
    if refs:
        i=refs[0][1];base=blocks[i]
        for j in range(max(0,i-2),min(len(blocks),i+3)):
            if j==i or abs(blocks[j]['page']-base['page'])>0:continue
            if CAP.match(blocks[j]['text']):continue
            nearby.append(blocks[j]['text'])
    # Method is secondary and intentionally never masquerades as a figure reference.
    method=[];in_method=False
    for b in blocks:
        t=b['text']
        if HEAD.match(t):in_method=True;continue
        if in_method and re.match(r'^\d+(?:\.\d+)*\s+[A-Z][A-Za-z ]{2,70}$',t):break
        if in_method:
            method.append(t)
            if sum(map(len,method))>4000:break
    if not method:
        # No method section confidently found: leave empty rather than invent a match.
        method=[]
    figure_text='\n\n'.join(f"[Page {r['page']}] {r['text']}" for r in chosen)
    nearby_text='\n\n'.join(nearby)[:3500]
    method_text='\n\n'.join(method)[:4000]
    # Compatible with existing UI/prompt field; figure references first.
    combined=figure_text or (f'[No explicit Figure {number} reference found in PDF body.]\n'+method_text if method_text else '')
    return {'figure_context':figure_text,'nearby_context':nearby_text,
            'method_section_context':method_text,'method_context':combined[:max_chars],
            'figure_references':chosen,'reference_count':len(refs),
            'context_status':'matched' if refs else 'no_explicit_reference',
            'context_extractor_version':'figure_aware_v2'}


def figure_page_context(doc, page_number, max_chars=4000):
    """Explicit fallback: genuine text from the figure's physical PDF page.
    It is page-local context, NOT an asserted figure reference or generated summary.
    """
    if not page_number or not 1 <= int(page_number) <= len(doc):
        return ''
    page_number = int(page_number)
    blocks = paragraphs(doc)
    chosen = []
    # Prefer the figure page. Adjacent pages are used only when it has no usable body text.
    for pages in ((page_number,), tuple(p for p in (page_number-1,page_number+1) if 1<=p<=len(doc))):
        for b in blocks:
            t=b['text']
            if b['page'] not in pages or CAP.match(t) or len(t)<90 or len(t.split())<15:
                continue
            if not re.search(r'[.!?;:]',t):
                continue
            chosen.append(f"[Page {b['page']}] {t}")
        if chosen: break
    return '\n\n'.join(chosen)[:max_chars]
