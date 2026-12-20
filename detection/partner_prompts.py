"""Partner-provided Multi-Step V2 prompts and reasoning-only JSON repair.
Source: partner_reference/multi_step.py and self_consistency.py.
"""
import json,re

def parse_with_repair(raw, parser):
    # Preserve the original parser and repair only malformed backslash escapes
    # inside the reasoning string. Never infer or change a prediction label.
    try:
        return parser(raw), 'strict'
    except Exception as original:
        pattern = r'("reasoning"\s*:\s*")((?:[^"\\]|\\[\s\S])*)(")'
        def fix(match):
            body = match.group(2)
            body = re.sub(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})|\\',
                          lambda m: '\\\\' if m.group() == '\\' else m.group(), body)
            return match.group(1) + body + match.group(3)
        repaired = re.sub(pattern, fix, raw)
        if repaired == raw:
            raise original
        return parser(repaired), 'reasoning_escape_repair'


EVIDENCE = '''Inspect this scientific architecture diagram for its origin (AI-generated versus human-created). Extract concrete observable evidence supporting each possibility: text and symbols, arrows and connections, layout, local rendering, and scientific plausibility. If caption/context is supplied, assess semantic consistency separately from origin. Note uncertainty and alternative explanations. Polished appearance or semantic consistency alone cannot establish provenance. Do not classify yet. Return ONLY a JSON object with keys ai_evidence, human_evidence, uncertainty, each containing a concise string. Avoid LaTeX escape sequences.'''
VERIFY = '''Reinspect the original diagram. Verify the prior evidence against visible details, reject unsupported observations, and consider whether each suspicious feature could result from human drawing, compression or layout. Semantic consistency does not establish origin. Do not classify yet. Return ONLY a JSON object with keys verified_evidence, rejected_evidence, uncertainty, each containing a concise string. Avoid LaTeX escape sequences.'''
FINAL = '''Using the original diagram and the supplied evidence analysis, decide whether this scientific architecture diagram is AI-generated or human-created. Consider evidence for both possibilities, reject unsupported claims and do not use polish or semantic consistency alone as evidence of origin. Return ONLY JSON with prediction (Human or AI), confidence (number 0 to 1), reasoning (brief evidence and uncertainty). Confidence is subjective, not calibrated. Avoid LaTeX escape sequences.'''
STRUCTURED = EVIDENCE.split('Do not classify yet.')[0] + '\nNext verify and challenge the observations as in a second analysis step. Finally classify.\n' + FINAL
STAGES = ('evidence','verify','final','structured')
PROMPTS = dict(evidence=EVIDENCE,verify=VERIFY,final=FINAL,structured=STRUCTURED)
LIMITS = {
    'evidence': 'Keep each JSON string under 65 words; total under 180 words.',
    'verify': 'Keep each JSON string under 65 words; total under 180 words.',
    'final': 'Keep reasoning under 150 words, including uncertainty. Use only the requested three keys.',
    'structured': 'Summarize extraction, verification and classification in reasoning under 150 words, including uncertainty. Use only prediction, confidence, reasoning as keys.'
}
V2_PROMPTS = {k: v + '\n' + LIMITS[k] + ' Return complete valid JSON; avoid repetition.' for k,v in PROMPTS.items()}
MAX_TOKENS = 1024

def parse_stage(stage, raw, parser):
    if stage in ('final','structured'):
        return parse_with_repair(raw, parser)[0]
    obj=json.loads(raw)
    keys=('ai_evidence','human_evidence','uncertainty') if stage=='evidence' else ('verified_evidence','rejected_evidence','uncertainty')
    if not isinstance(obj,dict) or not all(isinstance(obj.get(k),str) for k in keys):
        raise ValueError('Invalid evidence object')
    return {'evidence':{k:obj[k] for k in keys}}


