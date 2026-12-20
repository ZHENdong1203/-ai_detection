"""Two independent pipelines. Run `python entrypoints.py --help`."""
import argparse, json
import pipeline as core

DATA=core.DATA

def selected(years):
    return {r['candidate_id'] for r in core.read_jsonl(core.CANDIDATES) if r['year'] in years}

def run_extract(years,dpi):
    # core.extract is incremental and can process both groups; safe to run again.
    core.extract(dpi=dpi,years=years)
    print('Candidates in selected years:',len(selected(years)))

def run_generate(years,limit,model,delay):
    # Keep groups strictly isolated even when sharing the manifest.
    original=core.CANDIDATES
    subset=DATA/'_ai_candidates_temp.jsonl'
    rows=[r for r in core.read_jsonl(original) if r['year'] in years]
    subset.parent.mkdir(parents=True,exist_ok=True)
    subset.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    try:
        core.CANDIDATES=subset
        core.generate(limit,model,delay)
    finally:
        core.CANDIDATES=original
        subset.unlink(missing_ok=True)

def export_groups():
    from sample_text import source_text, with_pdf_context
    core.export()
    papers=core.unique_rows(core.MANIFEST,'paper_id')
    candidates=core.unique_rows(core.CANDIDATES,'candidate_id')
    reviews=core.unique_rows(core.REVIEWS,'candidate_id')
    ai=[]
    for g in core.read_jsonl(core.GENERATIONS):
        c=candidates.get(g.get('candidate_id'))
        if not c or int(c['year'])>2023 or g.get('status')!='ok':continue
        if reviews.get(g['candidate_id'],{}).get('approved') is not True:continue
        if not g.get('generated_path') or not (core.ROOT/g['generated_path']).is_file():continue
        c=with_pdf_context(c,papers,core.ROOT)
        text=source_text(c)
        ai.append({'sample_id':f"{g['candidate_id']}_{g.get('provider',g.get('model'))}_{g.get('mode','legacy')}",
                   'label':1,'label_name':'ai_generated','paper_id':c['paper_id'],
                   'year':c['year'],'venue':c['venue'],'image_path':g['generated_path'],
                   'reference_image':c['image_path'],'candidate_id':c['candidate_id'],**text,
                   'figure_context':c.get('figure_context',''),
                   'nearby_context':c.get('nearby_context',''),
                   'method_context':c.get('method_context',''),
                   'provider':g.get('provider',g.get('model')),'mode':g.get('mode','legacy'),
                   'prompt':g.get('prompt',''),'paper_url':c.get('paper_url','')})
    path=DATA/'ai_through2023.jsonl'
    path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in ai),encoding='utf-8')
    print(path.name,len(ai))

def main():
    p=argparse.ArgumentParser(description='AI architecture generation from papers through 2023')
    p.add_argument('entry',choices=['ai','export'])
    p.add_argument('action',nargs='?',choices=['crawl','extract','generate'])
    p.add_argument('--source',choices=['cvf','iclr-web','icml-web'],default='cvf')
    p.add_argument('--limit',type=int,default=20)
    p.add_argument('--delay',type=float,default=1.5)
    p.add_argument('--dpi',type=int,default=200)
    p.add_argument('--model',default='gpt-image-1')
    args=p.parse_args()
    if args.entry=='export':export_groups();return
    years=[2021,2022,2023]
    if args.action=='crawl':
        if args.source=='icml-web':
            from icml_web_crawler import crawl
            crawl(years,limit=args.limit,delay=args.delay)
        elif args.source=='iclr-web':
            from iclr_web_crawler import crawl
            crawl(years,limit=args.limit,delay=args.delay)
        else:core.crawl(years,args.limit,args.delay)
    elif args.action=='extract':run_extract(years,args.dpi)
    elif args.action=='generate' and args.entry=='ai':run_generate(years,args.limit,args.model,args.delay)
    else:p.error('Use crawl/extract/generate for ai')
if __name__=='__main__':main()
