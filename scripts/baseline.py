"""Run the unmodified upstream S4 StreamingSolver."""
import argparse,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from token_slam.solv3r_star import Solv3R
from token_slam.dataloader import list_images, load_images
from eval.streaming import StreamingSolver
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--frames',required=True);p.add_argument('--checkpoint');p.add_argument('--out',required=True);p.add_argument('--max-frames',type=int)
a=p.parse_args(); paths=list_images(a.frames,1,a.max_frames); size=load_images(paths[:1]).shape[-2:]
model=Solv3R.from_pretrained(a.checkpoint);solver=StreamingSolver(model,'S4',depth=True)
for path in paths: solver.push(load_images([path],size)[0])
r=solver.result();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
np.savez_compressed(out/'stream.npz',c2w=r.c2w,c2w_exit=r.c2w_exit,K=r.intrinsics,depth=r.depth,depth_conf=r.depth_conf,refreshed=r.refreshed)
