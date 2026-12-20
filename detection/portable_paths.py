"""Short, content-addressed experiment storage paths (Windows MAX_PATH safe)."""
import hashlib
import json
import os
from pathlib import Path

def short_run_id(prefix, config):
    value=json.dumps(config,sort_keys=True,ensure_ascii=False,separators=(',',':'))
    return prefix+'_'+hashlib.sha256(value.encode()).hexdigest()[:12]

def windows_extended(path):
    p=Path(path)
    if os.name!='nt':return p
    raw=str(p)
    if raw.startswith('\\\\?\\'):return p
    raw=os.path.abspath(raw)
    if raw.startswith('\\\\'):return Path('\\\\?\\UNC\\'+raw[2:])
    return Path('\\\\?\\'+raw)

def path_preflight(paths,windows=None):
    """Fail before API calls if user chose excessively long experimental path."""
    if windows is None:windows=os.name=='nt'
    if not windows:return
    for p in paths:
        if len(str(Path(p).absolute()))>=245:
            raise ValueError('Windows 实验输出路径过长，请缩短实验 ID 或移动工程目录：'+str(p))

def flat_checkpoint(stage,image_id,step):
    raw=json.dumps([str(image_id),str(step)],ensure_ascii=False,separators=(',',':'))
    return Path(stage)/'checkpoints'/(hashlib.sha256(raw.encode()).hexdigest()+'.json')
