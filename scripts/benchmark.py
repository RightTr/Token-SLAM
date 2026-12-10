"""Compare the upstream solver and Token-SLAM under identical inputs."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from token_slam.solv3r_star import Solv3R
from token_slam.dataloader import list_images, load_images
from eval.streaming import StreamingSolver
from token_slam import TokenSLAM,Config
from eval.streaming import _sync

class TracedBaseline(StreamingSolver):
    def __init__(self,model):
        super().__init__(model,'S4',depth=True);self.logs=[];self.rebuilds=[]
    def push(self,image):
        t=self.t+1; a=self.cfg.anchors; held=[] if t==a-1 else list(range(a))+self.memory.copy()
        active=list(range(a)) if t==a-1 else self.recent.copy()+[t]
        old_key=self.cache_key; answered=super().push(image)
        if answered:
            refresh=self.refreshed[-1]; calls=self.cfg.anchor_calls if t==a-1 else self.cfg.calls
            self.logs.append({'frame_id':t,'held':held,'active':active,'refresh':refresh,'calls':calls,
                              'view_updates':calls*(len(held)+len(active) if refresh else len(active))})
            if not refresh and held and self.cache_key!=old_key: self.rebuilds.append(t)
        return answered

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--frames',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True);p.add_argument('--max-frames',type=int)
a=p.parse_args();paths=list_images(a.frames,1,a.max_frames);size=load_images(paths[:1]).shape[-2:]
model=Solv3R.from_pretrained(a.checkpoint);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
results=[]
for kind in ('upstream','token_slam'):
    solver=TracedBaseline(model) if kind=='upstream' else TokenSLAM(model,Config())
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(model.device);_sync(model.device);start=time.perf_counter()
    for i,path in enumerate(paths):
        solver.push(load_images([path],size)[0])
        if i%50==0: print(kind,'frame',i,flush=True)
    _sync(model.device);elapsed=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated(model.device)
    r=solver.result(); logs=solver.logs
    rebuilds=solver.rebuilds if kind=='upstream' else [e['frame_id'] for e in solver.solver.cache_events]
    np.savez(out/f'{kind}.npz',c2w=r.c2w,c2w_exit=r.c2w_exit,intrinsics=r.intrinsics,depth=r.depth,depth_conf=r.depth_conf,refreshed=np.asarray(r.refreshed))
    results.append({'kind':kind,'elapsed_s':elapsed,'fps':len(paths)/elapsed,'gpu_peak_bytes':peak,
                    'solver_calls':sum(x['calls'] for x in logs),'view_updates':sum(x['view_updates'] for x in logs),
                    'residual_checks':sum(x['frame_id'] > 4 and (x['frame_id']-4) % 4 == 0 for x in logs),
                    'forward_calls_including_residual':sum(x['calls'] + (x['frame_id'] > 4 and (x['frame_id']-4) % 4 == 0) for x in logs),
                    'view_evaluations_including_residual':sum(x['view_updates'] + (len(x['held']) + len(x['active']) if x['frame_id'] > 4 and (x['frame_id']-4) % 4 == 0 else 0) for x in logs),
                    'refreshes':sum(r.refreshed),'logs':logs,'cache_rebuilds':rebuilds})
    del solver,r
with np.load(out/'upstream.npz') as left,np.load(out/'token_slam.npz') as right:
    comparison={}
    for k in ('c2w','c2w_exit','intrinsics','depth','depth_conf'):
        x,y=left[k],right[k];diff=np.abs(x-y)
        comparison[k]={'max_abs':float(np.max(diff)),'allclose':bool(np.allclose(x,y,rtol=1e-5,atol=1e-5)),'exact':bool(np.array_equal(x,y))}
    comparison['refresh_equal']=bool(np.array_equal(left['refreshed'],right['refreshed']))
comparison['windows_equal']=all(all(x[k]==y[k] for k in ('frame_id','held','active','refresh','calls')) for x,y in zip(results[0]['logs'],results[1]['logs'])) and len(results[0]['logs'])==len(results[1]['logs'])
comparison['cache_rebuilds_equal']=results[0]['cache_rebuilds']==results[1]['cache_rebuilds']
(out/'benchmark.json').write_text(json.dumps({'frames':len(paths),'comparison':comparison,'runs':results},indent=2)+'\n')
print(json.dumps(comparison,indent=2),flush=True)
if not all(v['allclose'] if isinstance(v,dict) else v for v in comparison.values()): raise SystemExit(1)
