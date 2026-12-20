"""Explicit, user-triggered API checks; no labels sent."""
import time
from .multi_agent_v4 import MultiAgentDetector, _call, encode_image

def diagnose(provider,path):
    results=[]
    try:
        detector=MultiAgentDetector(provider)
        image=encode_image(path)
    except Exception as exc:
        return [{'stage':'configuration/image','ok':False,'error':str(exc)}]
    for stage,images in [('text',[]),('single_image',[image]),('multi_image',[image,image])]:
        start=time.monotonic()
        try:
            _call(detector.client,detector.model,images,'Return JSON object with a field ok set to true.',provider,validator=lambda x: x if isinstance(x,dict) and x.get('ok') is True else (_ for _ in ()).throw(ValueError('Invalid diagnostic response')))
            results.append({'stage':stage,'ok':True,'seconds':round(time.monotonic()-start,2)})
        except Exception as exc:
            results.append({'stage':stage,'ok':False,'error':str(exc),'seconds':round(time.monotonic()-start,2)})
            if stage=='text':break
    return results
