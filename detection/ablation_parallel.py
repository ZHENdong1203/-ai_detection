"""Worker threads never access Streamlit; the UI consumes progress events."""
from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Empty
from .multi_agent_experiment import run


def events(samples, provider, mode, variants, run_name, profile, workers=3,evaluation_mode="strict",prompt_version="five_role_v5",threshold=.5,
           v8_schema=None,v8_model_path=None,v8_baseline_path=None):
    variants=tuple(dict.fromkeys(variants))
    if not variants:return
    queue = Queue()
    if prompt_version=='v8_adaptive_visual_agent':
        # V8 batches must NOT spawn independent full API runs per ablation.
        # One worker maintains a common evidence/checkpoint store and emits events.
        from .v8_agent_experiment import run_many
        from .v7 import NATIVE
        def shared():
            for v in variants:queue.put(('start',v,None))
            try:
                if profile or threshold!=.5:raise ValueError('V8 不接受历史 Profile 或手动阈值')
                def progress(i,n):
                    for v in variants:queue.put(('progress',v,(i,n)))
                out=run_many(samples,provider,variants,run_name,progress=progress,
                             notify=lambda msg:queue.put(('log',variants[0],msg)),
                             schema=v8_schema or NATIVE,frozen_model_path=v8_model_path,
                             baseline_path=v8_baseline_path,input_mode=mode)
                for v in variants:
                    rows,metrics,folder=out[v];queue.put(('done',v,(len(rows),metrics,str(folder))))
            except Exception as exc:
                for v in variants:queue.put(('error',v,str(exc)))
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(shared)
            while True:
                try:yield queue.get(timeout=.2)
                except Empty:
                    if future.done():break
            future.result()
        return
    def work(variant):
        queue.put(('start', variant, None))
        try:
            result, metrics, folder = run(samples, provider, mode, variant, run_name+'_'+variant,
                progress=lambda i,n: queue.put(('progress',variant,(i,n))),
                evidence_profile_version=profile,evaluation_mode=evaluation_mode,prompt_version=prompt_version,threshold=threshold,
                notify=lambda msg: queue.put(('log',variant,msg)))
            queue.put(('done',variant,(len(result),metrics,str(folder))))
        except Exception as exc:
            queue.put(('error',variant,str(exc)))
    with ThreadPoolExecutor(max_workers=min(workers,len(variants))) as pool:
        futures=[pool.submit(work,v) for v in variants]
        while True:
            try: yield queue.get(timeout=.2)
            except Empty:
                if all(f.done() for f in futures): break
        for f in futures: f.result()
