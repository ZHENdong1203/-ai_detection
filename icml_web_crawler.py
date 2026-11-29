"""ICML official PMLR proceedings crawler."""
import hashlib
import time
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup
import pipeline as core
from crawl_utils import download_pdf

VOLUMES={2021:139,2022:162,2023:202,2024:235,2025:267}

def crawl(years,limit=20,delay=1.5):
    known=core.unique_rows(core.MANIFEST,'paper_id')
    with requests.Session() as session:
        for year in years:
            index=f'https://proceedings.mlr.press/v{VOLUMES[year]}/'
            soup=BeautifulSoup(core.get(index,session).text,'html.parser')
            links=list(dict.fromkeys(urljoin(index,a['href']) for a in soup.select('p.links a[href]') if a.get_text(strip=True).lower()=='abs'))
            if not links:raise RuntimeError(f'No papers found: {index}')
            count=0
            for url in links:
                if limit and count>=limit:break
                pid=hashlib.sha1(url.encode()).hexdigest()[:16]
                if pid in known:continue
                try:
                    page=BeautifulSoup(core.get(url,session).text,'html.parser')
                    title=page.select_one('meta[name="citation_title"]')
                    pdf=page.select_one('meta[name="citation_pdf_url"]')
                    if not title or not pdf:continue
                    path=core.DATA/'pdfs'/str(year)/f'{pid}.pdf'
                    if not path.exists() and not download_pdf(pdf['content'],path):continue
                    screening=core.screen_architecture_pdf(path)
                    if not screening['eligible']:
                        print('Skipped: no architecture evidence:',title['content'])
                        continue
                    abstract=page.select_one('#abstract')
                    row=dict(paper_id=pid,venue='ICML',year=year,title=title['content'],
                             architecture_screening=screening,
                             abstract=abstract.get_text(' ',strip=True) if abstract else '',
                             paper_url=url,pdf_url=pdf['content'],pdf_path=str(path.relative_to(core.ROOT)),
                             source_api='pmlr_web',acceptance_verified=True,acceptance_source=index,
                             source_label='high_confidence_human' if year<=2022 else 'unverified_original')
                    core.write_jsonl(core.MANIFEST,row);known[pid]=row;count+=1
                except requests.RequestException as error:print('ICML paper failed:',url,error)
                finally:time.sleep(max(0,delay))
            print(f'ICML {year}: {count} new papers saved')
