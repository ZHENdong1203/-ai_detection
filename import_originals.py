"""Copy missing project assets locally. Never overwrite existing files."""
import argparse, shutil, json
from pathlib import Path
from collections import Counter
from filecmp import cmp
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path,help='Old project data directory')
    src=parser.parse_args().source.resolve()
    dest=Path(__file__).resolve().parent/'data'/'original_2024_2025'
    if not all((src/n).is_dir() for n in ('candidates','pdfs')):
        parser.error('请选择旧项目中包含 candidates 和 pdfs 的 data 目录')
    dest.mkdir(parents=True,exist_ok=True)
    stats=Counter()
    for n in ('papers.jsonl','candidates.jsonl','architecture_screening.jsonl','original_figure_reviews.jsonl','candidates','pdfs'):
        folder=src/n
        for f in folder.rglob('*') if folder.is_dir() else [folder]:
            if not f.is_file() or f.is_symlink(): continue
            if folder.is_dir() and f.suffix.lower() not in ('.png','.jpg','.jpeg','.webp','.pdf'):continue
            out=dest/f.relative_to(src)
            if out.exists():
                if not cmp(f,out,shallow=False):
                    print('保留已有版本，请核对差异',out)
                    stats['冲突']+=1
                continue
            out.parent.mkdir(parents=True,exist_ok=True)
            with f.open('rb') as source,out.open('xb') as target:
                shutil.copyfileobj(source,target)
            shutil.copystat(f,out)
            stats['新增']+=1
    print(dest,dict(stats))
    for name,key in [('candidates','image_path'),('papers','pdf_path')]:
        with (dest/(name+'.jsonl')).open(encoding='utf-8-sig') as file:
            paths={Path(json.loads(line)[key].replace(chr(92),'/')) for line in file if line.strip()}
        missing=sum(not dest.joinpath(*p.parts[1:]).is_file() for p in paths)
        print(name,'缺失',missing,'/',len(paths))
        if missing: stats['缺失']+=missing
    if stats['缺失'] or stats['冲突']:raise SystemExit(1)
if __name__=='__main__':main()
