"""Crawl the official ICLR conference website without the OpenReview API."""
import hashlib
import re
import time
from urllib.parse import urljoin, urlparse, parse_qs

from bs4 import BeautifulSoup
from . import pipeline as core
from .crawl_utils import download_pdf, arxiv_id_for_title
import requests


def paper_links(html, index, year):
    soup = BeautifulSoup(html, 'html.parser')
    result = {}
    for a in soup.find_all('a', href=True):
        url = urljoin(index, a['href'].strip())
        if urlparse(url).netloc == 'iclr.cc' and re.fullmatch(rf'/virtual/{year}/poster/\d+', urlparse(url).path):
            result[url] = a.get_text(' ', strip=True)
    return result


def crawl(years, limit=20, delay=1.5):
    known = core.unique_rows(core.MANIFEST, 'paper_id')
    with requests.Session() as session:
        for year in years:
            index = f'https://iclr.cc/virtual/{year}/papers.html'
            links = paper_links(core.get(index, session).text, index, year)
            if not links:
                raise RuntimeError(f'No public paper links found at {index}; check the page layout/access.')
            print(f'ICLR {year}: {len(links)} official conference paper pages')
            count = 0
            for page_url, title in sorted(links.items(),key=lambda item:-core.paper_priority(item[1])):
                if limit and count >= limit:
                    break
                try:
                    page = BeautifulSoup(core.get(page_url, session).text, 'html.parser')
                    forum_id = ''
                    pdf_urls = []
                    for a in page.find_all('a', href=True):
                        url = urljoin(page_url, a['href'])
                        parsed = urlparse(url)
                        if parsed.netloc == 'openreview.net' and parsed.path == '/forum':
                            forum_id = parse_qs(parsed.query).get('id', [''])[0]
                        if parsed.path.lower().endswith('.pdf') and not parsed.netloc.endswith('openreview.net'):
                            pdf_urls.append(url)
                    pid = hashlib.sha1((f'openreview:{forum_id}' if forum_id else page_url).encode()).hexdigest()[:16]
                    if pid in known:
                        continue
                    path = core.DATA / 'pdfs' / str(year) / f'{pid}.pdf'
                    if path.exists() and not core.screen_architecture_pdf(path)['eligible']:
                        continue
                    pdf_url = next((url for url in pdf_urls if download_pdf(url, path)), '')
                    aid = None
                    if not pdf_url:
                        aid = arxiv_id_for_title(title)
                        if aid:
                            url = f'https://arxiv.org/pdf/{aid}'
                            if download_pdf(url, path):
                                pdf_url = url
                    if not pdf_url:
                        print(f'Skipped: no accessible non-OpenReview PDF or matching arXiv title: {title}')
                        continue
                    screening=core.screen_architecture_pdf(path)
                    if not screening['eligible']:
                        print(f'Skipped: no architecture evidence: {title}')
                        continue
                    abstract = page.select_one('#abstractText')
                    row = dict(paper_id=pid, venue='ICLR', year=year, title=title,
                               architecture_screening=screening,
                               abstract=abstract.get_text(' ', strip=True) if abstract else '',
                               paper_url=page_url, pdf_url=pdf_url, pdf_path=str(path.relative_to(core.ROOT)),
                               source_api='iclr_web', acceptance_verified=True, acceptance_source=index,
                               forum_id=forum_id, arxiv_id=aid or '',
                               source_label='high_confidence_human' if year <= 2022 else 'unverified_original')
                    core.write_jsonl(core.MANIFEST, row)
                    known[pid] = row
                    count += 1
                except requests.RequestException as error:
                    print(f'Paper page failed: {page_url}: {error}')
                finally:
                    time.sleep(max(0, delay))
            print(f'ICLR {year}: {count} new papers saved')
