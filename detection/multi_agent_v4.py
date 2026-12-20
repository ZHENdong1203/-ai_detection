"""Five-role VLM detector. No ground-truth or human annotations are sent to models."""
import json, re, time, hashlib, os
from urllib.parse import urlsplit
from .baseline import model_settings, encode_image
from openai import OpenAI

ROLES = {
 'visual': 'Inspect typography, visual artifacts, icon rendering and alignment. Describe observable facts only.',
 'structure': 'Inspect arrow endpoints, connectivity, flow and topology. Describe observable facts only.',
 'semantic': 'Inspect labels, component semantics and scientific coherence. Plausibility alone does not prove human origin.',
}
PROMPT_VERSION = 'five_role_v4'
ABLATIONS = ('full','no_preprocess','no_visual','no_structure','no_semantic','no_validator','single_structured','preprocess_v2')

def _parse(raw):
    raw=re.sub(r'^```(?:json)?\s*|\s*```$','',raw.strip(),flags=re.I)
    try:return json.loads(raw)
    except json.JSONDecodeError:
        m=re.search(r'\{.*\}',raw,re.S)
        if not m:raise ValueError('Model did not return JSON: '+raw[:180])
        return json.loads(m.group())

def _call(client,model,image,text,provider,notify=lambda msg: None, validator=None):
    kwargs={'model':model,'messages':[{'role':'user','content':[{'type':'text','text':text}, *[{'type':'image_url','image_url':{'url':u}} for u in (image if isinstance(image,list) else [image] if image else [])]]}]}
    if provider=='qwen':kwargs['temperature']=0
    last=None
    for attempt in range(3):
        try:
            notify(f"API 请求：{model}，第 {attempt+1}/3 次尝试")
            response=client.chat.completions.create(**kwargs)
            obj=_parse(response.choices[0].message.content or '')
            if validator is not None: obj=validator(obj)
            usage=response.usage
            return obj,{'prompt_tokens':getattr(usage,'prompt_tokens',None),'completion_tokens':getattr(usage,'completion_tokens',None)}
        except Exception as exc:
            last=exc
            notify(f"API 异常：{type(exc).__name__}; HTTP={getattr(exc, 'status_code', None)}; cause={type(exc.__cause__).__name__}: {exc}")
            if getattr(exc, "status_code", None) in (400,401,403,404,413,422): break
            if attempt<2:time.sleep(2**attempt)
    raise RuntimeError(f'Multi-Agent API failed: {type(last).__name__}: {last}; cause={type(last.__cause__).__name__}: {last.__cause__}') from last

def _context(sample,mode):
    if mode=='image_only':return ''
    if mode!='context_aware':raise ValueError('Invalid input mode')
    return '\nCaption: '+str(sample.get('caption') or '')[:3000]+'\nPaper context: '+str(sample.get('context') or '')[:6000]

class MultiAgentDetector:
    def __init__(self,provider='gpt',input_mode='image_only',ablation='full',evidence_profile=None):
        if ablation not in ABLATIONS:raise ValueError('Unknown ablation')
        self.provider=provider;self.input_mode=input_mode;self.ablation=ablation;self.evidence_profile=evidence_profile
        key,base,self.model=model_settings(provider)
        if not key:raise ValueError(f'Missing API key for {provider}')
        self.client=OpenAI(api_key=key,base_url=base,timeout=float(os.getenv("AGENT_API_TIMEOUT", "120")),max_retries=0)

    def predict(self,sample,notify=lambda msg: None):
        notify(f"读取图片：{sample['image_path']}")
        image=encode_image(sample['image_path']);context=_context(sample,self.input_mode)
        trace={};usage=[]
        if self.ablation not in ('no_preprocess','no_visual','single_structured'):
            notify("开始 OpenCV 预处理")
            from .visual_preprocess import analyze
            if self.ablation=='preprocess_v2':
                from .visual_preprocess_v2 import analyze
            trace['visual_preprocess']=analyze(sample['image_path'])
            notify('OpenCV 预处理完成')
        def call(name,prompt):
            notify(f"开始 Agent：{name}")
            obj,tokens=_call(self.client,self.model,image,prompt+context,self.provider,notify)
            notify(f"Agent 完成：{name}")
            trace[name]=obj;usage.append(tokens)
            return obj
        if self.ablation=='single_structured':
            evidence=call('single_structured','Inspect visual, structural and semantic evidence. Return JSON {"observations":[{"feature":"...","finding":"...","source_value":"weak|moderate|strong"}]} . Avoid equating clean style with human origin.')
            evidence_bundle={'single_structured':evidence}
        else:
            evidence_bundle={}
            for role,instruction in ROLES.items():
                if self.ablation=='no_'+role:continue
                
                if self.evidence_profile:
                    from .evidence_profile import guidance
                    instruction += '\n' + guidance(self.evidence_profile,role)
                if role=='visual' and 'visual_preprocess' in trace:
                    instruction += '\nLocal image tool evidence (candidate specks, bright patches, texture and flat-fill color residuals, not proof of AI; low eligible coverage means limited evidence; compression, text and rendering can confound): '+json.dumps(trace['visual_preprocess'])
                evidence_bundle[role]=call(role,instruction+' Return JSON {"observations":[{"finding":"observable statement","location":"where","reliability":"high|medium|low"}]}. Do not predict source.')
        if self.ablation!='no_validator' and self.ablation!='single_structured':
            validated=call('validator','Verify the following claims against the image. Reject unsupported statements and flag weak source attribution. Return JSON {"verified":[{"claim":"...","verdict":"supported|partial|unsupported","diagnostic_value":"high|low|uncertain"}],"summary":"..."}. Claims: '+json.dumps(evidence_bundle,ensure_ascii=False)[:14000])
        else:validated=None
        decision=call('decision','Determine whether this scientific architecture diagram is Human or AI generated. Use the following evidence, avoid relying solely on aesthetics or scientific plausibility. Evidence is not ground truth. Return JSON {"prediction":"Human|AI","confidence":0.0,"reasoning":"concise grounded explanation"}. Evidence: '+json.dumps({'agents':evidence_bundle,'validator':validated},ensure_ascii=False)[:18000])
        label=str(decision.get('prediction','')).strip().lower()
        if label not in ('ai','human'):raise ValueError('Invalid decision label: '+label)
        confidence=float(decision.get('confidence',.5))
        if not 0<=confidence<=1:raise ValueError('Confidence out of range')
        return {'prediction':int(label=='ai'),'confidence':confidence,'reasoning':str(decision.get('reasoning','')),
                'agent_trace':trace,'ablation':self.ablation,'provider':self.provider,'model':self.model,
                'input_mode':self.input_mode,'prompt_version':PROMPT_VERSION,'evidence_profile_version':self.evidence_profile.get('version') if self.evidence_profile else None,'api_calls':len(usage),
                'prompt_tokens':sum(x['prompt_tokens'] or 0 for x in usage),
                'completion_tokens':sum(x['completion_tokens'] or 0 for x in usage)}
