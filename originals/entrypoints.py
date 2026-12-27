import argparse
from . import pipeline as core

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action', choices=['crawl','extract'])
    p.add_argument('--source',choices=['cvf','icml-web','iclr-web'],default='cvf')
    p.add_argument('--limit',type=int,default=20)
    p.add_argument('--delay',type=float,default=1.5)
    p.add_argument('--dpi',type=int,default=200)
    args=p.parse_args()
    core.DATA.mkdir(parents=True,exist_ok=True)
    years=[2024,2025]
    if args.action=='extract':
        return core.extract(dpi=args.dpi,years=years)
    if args.source=='icml-web':
        from .icml_web_crawler import crawl
    elif args.source=='iclr-web':
        from .iclr_web_crawler import crawl
    else:
        crawl=core.crawl
    crawl(years,limit=args.limit,delay=args.delay)

if __name__=='__main__':
    main()
