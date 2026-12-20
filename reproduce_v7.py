"""Reproduce matching GPT/Qwen Baseline + V6 results from ZIP without API calls."""
import argparse
import json
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from detection import v7

def run(zip_path,out,verify_images=False,input_mode="image_only"):
    if input_mode not in v7.INPUT_MODES:raise ValueError("未知输入模式")
    out=Path(out)
    with ZipFile(zip_path) as archive, tempfile.TemporaryDirectory(prefix='v7_replay_') as temp:
        # Read exactly the two files required from each experiment. Never extract
        # arbitrary archive member paths, links, or unrelated files.
        matched={}
        for name in archive.namelist():
            p=PurePosixPath(name)
            if p.name!='config.json':continue
            config=json.loads(archive.read(name).decode('utf-8-sig'))
            provider,method=config.get('provider'),config.get('method')
            if provider not in ('gpt','qwen') or config.get('input_mode')!=input_mode:continue
            if method=='multi_agent' and config.get('prompt_version')!='five_role_v6':continue
            if method not in ('baseline','multi_agent'):continue
            key=(provider,method)
            if key in matched:raise ValueError(f'ZIP 有多个 {key} 实验，请指定单独运行目录')
            prediction=str(p.parent/'predictions.jsonl')
            for member in (name,prediction):
                if archive.getinfo(member).file_size>200*1024*1024:raise ValueError('实验文件过大')
            folder=Path(temp)/('_'.join(key));folder.mkdir()
            (folder/'config.json').write_bytes(archive.read(name))
            (folder/'predictions.jsonl').write_bytes(archive.read(prediction))
            matched[key]=folder
        if not matched:raise ValueError('ZIP 未包含所选输入模式的合法实验')
        reports={}
        for provider in ('gpt','qwen'):
            b=matched.get((provider,'baseline'));a=matched.get((provider,'multi_agent'))
            if not b and not a:continue
            if not b or not a:raise ValueError(f'{provider} 缺少 Baseline / V6 配对实验')
            reports[provider]=v7.run_development(v7.replay(b,a,verify_images),out/(provider+'_development' if input_mode=='image_only' else provider+'_context_aware_development'))
            m=reports[provider]['metrics']
            print(f"{provider}: {m['baseline']['accuracy']:.2%} → {m['v7_fusion']['accuracy']:.2%}")
        return reports

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--zip',required=True)
    p.add_argument('--out',default='reports/reproduced');p.add_argument('--verify-images',action='store_true')
    p.add_argument('--input-mode',choices=v7.INPUT_MODES,default='image_only')
    args=p.parse_args();run(args.zip,args.out,args.verify_images,args.input_mode)
