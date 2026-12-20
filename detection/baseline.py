"""GPT / Qwen vision zero-shot detector. Image-only and context-aware modes."""
import base64,io,json,os,re,time,hashlib
from pathlib import Path
from PIL import Image
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1]/'.env',encoding='utf-8-sig')

PROMPT='''You are evaluating whether a scientific architecture diagram was human-created or AI-generated.
Consider textual artifacts, line/arrow consistency, diagram layout, and scientific plausibility.
Both humans and AI can make mistakes; avoid simplistic rules. Do not assume the image is AI because it looks polished.
Return ONLY JSON: {"prediction":"Human" or "AI", "confidence":0.0 to 1.0, "reasoning":"brief visual evidence"}.
Confidence is your subjective estimate, not a calibrated probability.'''

PROMPT_VERSION = 'direct_vlm_v1'
PROMPT_HASH = hashlib.sha256(PROMPT.encode('utf-8')).hexdigest()

def model_settings(provider):
    if provider=='gpt':
        return (os.getenv('GPT_EVAL_API_KEY') or os.getenv('OPENAI_API_KEY'),os.getenv('GPT_EVAL_BASE_URL') or os.getenv('OPENAI_BASE_URL') or 'https://api.openai.com/v1',os.getenv('DETECT_GPT_MODEL') or os.getenv('GPT_EVAL_MODEL') or 'gpt-4.1')
    if provider=='qwen':
        return (os.getenv('QWEN_API_KEY'),os.getenv('QWEN_BASE_URL') or 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1',os.getenv('DETECT_QWEN_MODEL') or os.getenv('QWEN_MODEL') or 'qwen-vl-max')
    raise ValueError('Unsupported detector: '+provider)


def encode_image(path):
    with Image.open(path) as im:
        im=im.convert('RGB');im.thumbnail((1600,1600))
        buf=io.BytesIO();im.save(buf,format='JPEG',quality=90)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')


def parse_result(content):
    raw=content.strip();raw=re.sub(r'^```(?:json)?\s*|\s*```$','',raw,flags=re.I)
    try: obj=json.loads(raw)
    except json.JSONDecodeError:
        match=re.search(r'\{.*\}',raw,re.S)
        if not match:raise ValueError('No JSON in detector response: '+raw[:200])
        obj=json.loads(match.group())
    label=str(obj.get('prediction','')).strip().lower()
    if label not in ('ai','human'):raise ValueError('Invalid prediction: '+str(label))
    confidence=float(obj.get('confidence',.5))
    if not 0<=confidence<=1:raise ValueError('Confidence out of range')
    return {'prediction':1 if label=='ai' else 0,'confidence':confidence,'reasoning':str(obj.get('reasoning',''))[:3000]}


def detect(sample,provider='gpt',input_mode='image_only',max_retries=2):
    from openai import OpenAI
    key,base,model=model_settings(provider)
    if not key:raise ValueError(f'Missing API key for {provider}')
    client=OpenAI(api_key=key,base_url=base,timeout=120,max_retries=0)
    text=PROMPT
    if input_mode=='context_aware':
        text+='\n\nFigure caption:\n'+str(sample.get('caption') or '')[:3000]
        text+='\n\nPaper context:\n'+str(sample.get('context') or '')[:6000]
    elif input_mode!='image_only':raise ValueError('Invalid input mode')
    content=[{'type':'text','text':text},{'type':'image_url','image_url':{'url':encode_image(sample['image_path'])}}]
    last=None
    for attempt in range(max_retries+1):
        try:
            kwargs={'model':model,'messages':[{'role':'user','content':content}]}
            # Reasoning-model endpoints may reject temperature. Do not pass it to GPT.
            if provider=='qwen':kwargs['temperature']=0
            response=client.chat.completions.create(**kwargs)
            raw_response=response.choices[0].message.content or ''
            parsed=parse_result(raw_response)
            parsed.update({'raw_response':raw_response,'prompt_version':PROMPT_VERSION,'prompt_hash':PROMPT_HASH})
            usage=getattr(response,'usage',None)
            parsed.update({'provider':provider,'model':model,'input_mode':input_mode,
              'prompt_tokens':getattr(usage,'prompt_tokens',None),'completion_tokens':getattr(usage,'completion_tokens',None),'api_calls':attempt+1})
            return parsed
        except Exception as exc:
            last=exc
            if attempt<max_retries:time.sleep(min(2**attempt,8))
    raise RuntimeError(f'Detector failed after retries: {last}')
