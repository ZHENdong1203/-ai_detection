"""Shared PDF download and exact-title arXiv lookup helpers."""
import re, time, xml.etree.ElementTree as ET
import unicodedata
from threading import Lock
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ARXIV_NS="http://www.w3.org/2005/Atom"
_arxiv_lock=Lock()
_last_arxiv=[0.0]

def session():
    s=requests.Session()
    s.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1.5,status_forcelist=[429,500,502,503,504])))
    s.headers['User-Agent']='ArchDiagramResearchCrawler/1.0 (academic dataset research)'
    return s

def download_pdf(url,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.pdf.tmp')
    try:
        with session() as s, s.get(url,timeout=(20,180),stream=True) as r:
            r.raise_for_status()
            with tmp.open('wb') as f:
                for chunk in r.iter_content(65536):
                    if chunk:f.write(chunk)
        if tmp.stat().st_size<5000 or tmp.open('rb').read(5)!=b'%PDF-':
            return False
        tmp.replace(path)
        return True
    except Exception as e:
        print('PDF download failed:',str(e)[:120])
        return False
    finally:
        tmp.unlink(missing_ok=True)

def title_key(title):
    words=re.findall(r'\w+',unicodedata.normalize('NFKC',title).casefold())
    return ''.join(w[:-1] if len(w)>4 and w.endswith('s') and not w.endswith('ss') else w for w in words)


def arxiv_id_for_title(title,delay=3.5):
    with _arxiv_lock:
        wait=delay-(time.monotonic()-_last_arxiv[0])
        if wait>0:time.sleep(wait)
        _last_arxiv[0]=time.monotonic()
        try:
            with session() as s:
                # Search by the distinctive prefix; published titles can differ slightly.
                query=' '.join(re.findall(r'\w+',title)[:5])
                r=s.get('https://export.arxiv.org/api/query',params={'search_query':f'ti:"{query}"','max_results':20},timeout=30)
                r.raise_for_status()
            root=ET.fromstring(r.content)
            for entry in root.findall(f'{{{ARXIV_NS}}}entry'):
                t=entry.findtext(f'{{{ARXIV_NS}}}title','')
                if title_key(t)!=title_key(title):continue
                u=entry.findtext(f'{{{ARXIV_NS}}}id','')
                m=re.search(r'/abs/(\d{4}\.\d{4,5})',u)
                if m:return m.group(1)
        except Exception as e:print('arXiv lookup failed:',str(e)[:100])
    return None

