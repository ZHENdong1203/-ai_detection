"""Two-stage architecture figure generation; credentials loaded from .env."""
import base64, io, os, re
from pathlib import Path
import requests
from PIL import Image
from openai import OpenAI

MODES = {
 'image_basic': '① 原图 + Caption + Context → 文字 Prompt（基础粒度）',
 'text_basic': '② Caption + Context → 文字 Prompt（基础粒度）',
 'image_detailed': '③ 原图 + Caption + Context → 文字 Prompt（精细粒度）',
 'text_detailed': '④ Caption + Context → 文字 Prompt（精细粒度）',
}
PROVIDERS = ('gpt', 'qwen', 'volcengine')

def settings(provider):
    if provider == 'gpt':
        return os.getenv('OPENAI_API_KEY'), os.getenv('OPENAI_BASE_URL') or 'https://api.openai.com/v1', os.getenv('OPENAI_IMAGE_MODEL') or 'gpt-image-1'
    if provider == 'qwen':
        return os.getenv('QWEN_API_KEY'), os.getenv('QWEN_BASE_URL') or 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1', os.getenv('QWEN_IMAGE_MODEL') or 'qwen-image'
    if provider == 'volcengine':
        return os.getenv('ARK_API_KEY'), os.getenv('ARK_BASE_URL') or 'https://ark.cn-beijing.volces.com/api/v3', os.getenv('ARK_IMAGE_MODEL') or 'doubao-seedream-5-0-flash-260915'
    raise ValueError('Unknown provider')

def make_prompt(row, image_path, mode, granularity=None):
    if mode not in MODES: raise ValueError('Unknown mode')
    detailed = mode.endswith('detailed')
    controls = granularity or {'spatial': True, 'colors': True, 'labels': True, 'connections': True}
    detail = ('Describe a reproducible scientific figure in detail. Explicitly specify ' +
              ', '.join(k for k,v in controls.items() if v) + '. ' if detailed else
              'Describe the main components and scientific flow without prescribing decorative details. ')
    instruction = ('You are a scientific architecture diagram prompt designer. Output ONLY an English image-generation prompt, not an image. '
                   'Describe an original, legible, publication-quality diagram. Preserve factual modules and relations; never invent unsupported details. '
                   + detail + 'White background, readable labels, clear arrows. No watermark or paper title. ' +
                   ('Use the attached original diagram as evidence, with caption/context; note uncertain details rather than inventing.'
                    if mode.startswith('image_') else 'No original figure is available. Infer only what caption/context supports.'))
    content = f"FIGURE CAPTION:\n{row.get('caption','')[:3000]}\n\nMETHOD CONTEXT:\n{row.get('method_context','')[:10000]}"
    # GPT vision is used as a common prompt compiler, so provider comparison uses the same text prompt.
    key=os.getenv('PROMPT_API_KEY') or os.getenv('OPENAI_API_KEY')
    if not key: raise ValueError('Set PROMPT_API_KEY or OPENAI_API_KEY for prompt compilation')
    client=OpenAI(api_key=key,base_url=os.getenv('PROMPT_BASE_URL') or os.getenv('OPENAI_BASE_URL') or 'https://api.openai.com/v1')
    user_content=[{'type':'text','text':content}]
    if mode.startswith('image_'):
        with Image.open(image_path) as im:
            im.thumbnail((1600,1600)); buf=io.BytesIO();im.convert('RGB').save(buf,format='JPEG',quality=88)
        user_content.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()}})
    result=client.chat.completions.create(model=os.getenv('PROMPT_MODEL') or 'gpt-4.1',messages=[{'role':'system','content':instruction},{'role':'user','content':user_content}])
    return result.choices[0].message.content.strip()

def render(provider,prompt):
    key,base,model=settings(provider)
    if not key: raise ValueError('Missing API key for '+provider)
    if provider=='volcengine':
        response=requests.post(base.rstrip('/')+'/images/generations',
            headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},
            json={'model':model,'prompt':prompt,'size':os.getenv('ARK_IMAGE_SIZE') or '2K',
                  'watermark':False,'response_format':'url'},timeout=240)
        if not response.ok:
            raise RuntimeError(f'Volcengine image API HTTP {response.status_code}: {response.text[:1200]}')
        data=response.json().get('data') or []
        if not data: raise ValueError('Volcengine returned no image data')
        item=data[0]
        if item.get('b64_json'): return base64.b64decode(item['b64_json']),model
        if item.get('url'):
            img=requests.get(item['url'],timeout=180);img.raise_for_status();return img.content,model
        raise ValueError('Volcengine returned neither image URL nor base64 data')
    client=OpenAI(api_key=key,base_url=base,timeout=180)
    result=client.images.generate(model=model,prompt=prompt,size='1024x1024' if provider=='gpt' else '1024x1024')
    item=result.data[0]
    if getattr(item,'b64_json',None):return base64.b64decode(item.b64_json),model
    if getattr(item,'url',None):
        resp=requests.get(item.url,timeout=180);resp.raise_for_status();return resp.content,model
    raise ValueError('Image generation returned no image')
