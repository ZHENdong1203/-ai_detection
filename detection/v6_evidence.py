"""Relative evidence and explicit tie handling, independent of API client."""
VERIFY_V6='''Verify observations against the image. A feature need not be exclusive to one source to be informative. Assess relative support, not proof. Keep partial observations with appropriately reduced strength. Do not assign direction solely from quality or context agreement. Deduplicate physical anomalies. Return JSON object with verified array; each item must contain evidence_id, observation_validity (supported, partial, unsupported), grade (strong_ai, moderate_ai, weak_ai, neutral, weak_human, moderate_human, strong_human), and alternative_explanations. Use neutral only when no relative support can be justified. Never invent directional evidence.'''
DECIDE_V6='''Compare both source hypotheses using independent observations, including weak signals. Reinspect the image and consider counterevidence; avoid counting duplicates. Return JSON with ai_score (number between zero and one, higher supports AI), evidence_uncertainty (number between zero and one), best_guess (ai, human, or uncertain), reasoning (concise explanation). Give a comparative estimate, not a calibrated probability. A midpoint represents a tie; do not default to either class. If evidence is insufficient, report uncertainty. Do not copy a fixed numeric example.'''
GRADES={'strong_ai':('ai',1.),'moderate_ai':('ai',.6),'weak_ai':('ai',.3),'neutral':('neutral',0.),'weak_human':('human',.3),'moderate_human':('human',.6),'strong_human':('human',1.)}
def normalize(claims,verified):
    lookup={c['evidence_id']:c for c in claims};out=[];seen=set()
    for v in verified['verified']:
        k=v['evidence_id'];valid=v['observation_validity']
        if k not in lookup or k in seen or valid not in ('supported','partial'):continue
        direction,strength=GRADES[v['grade']];seen.add(k)
        out.append({**lookup[k],'grade':v['grade'],'observation_validity':valid,'source_direction':direction,'diagnostic_strength':strength*(.5 if valid=='partial' else 1),'alternative_explanations':str(v.get('alternative_explanations',''))[:600]})
    return out

def classify(score,threshold,best_guess):
    if best_guess not in ('ai','human','uncertain'):raise ValueError('Invalid best_guess')
    if score==threshold:return {'ai':1,'human':0,'uncertain':None}[best_guess]
    return int(score>threshold)

def health(rows):
    from collections import Counter
    scores=[r['ai_score'] for r in rows if 'ai_score' in r];pred=Counter(r.get('prediction') for r in rows)
    ev=[e for r in rows for e in r.get('agent_trace',{}).get('decision_evidence',[]) if 'source_direction' in e]
    return {'n':len(rows),'unique_scores':len(set(scores)),'dominant_fraction':max(pred.values(),default=0)/max(1,len(rows)),'neutral_fraction':sum(e['source_direction']=='neutral' for e in ev)/len(ev) if ev else None,'abstained':pred[None]}


def validate_output(role, obj):
    if role == 'decision':
        if isinstance(obj,list) and len(obj)==1: obj=obj[0]
        if not isinstance(obj,dict): raise ValueError('decision: expected object')
        import math
        for key in ('ai_score','evidence_uncertainty'):
            if key not in obj or not math.isfinite(float(obj[key])) or not 0<=float(obj[key])<=1: raise ValueError('decision: invalid '+key)
        if obj.get('best_guess') not in ('ai','human','uncertain'): raise ValueError('decision: invalid best_guess')
        return obj
    key='verified' if role=='validator' else 'observations'
    if isinstance(obj,list):
        obj=obj[0] if len(obj)==1 and isinstance(obj[0],dict) and key in obj[0] else {key:obj}
    if not isinstance(obj,dict) or not isinstance(obj.get(key),list): raise ValueError(role+': expected '+key+' array')
    for item in obj[key]:
        if not isinstance(item,dict): raise ValueError(role+': invalid array item')
        if role=='validator' and (not isinstance(item.get('evidence_id'),str) or item.get('observation_validity') not in ('supported','partial','unsupported') or item.get('grade') not in GRADES): raise ValueError('validator: invalid evidence schema')
        if role!='validator' and not isinstance(item.get('finding'),str): raise ValueError(role+': missing finding')
    return obj
