"""Run graph-guided Token-SLAM."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from token_slam.solv3r import Solv3R
from token_slam.dataloader import TUMRGBDDataset, list_images, load_images
from token_slam.system import StreamResult
from eval.viewer import save_stream_viewer
from eval.viewer.pack import to_u8
from token_slam import TokenSLAM, load_config


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames', required=True); p.add_argument('--out', required=True)
    p.add_argument('--checkpoint'); p.add_argument('--config'); p.add_argument('--max-frames',type=int)
    p.add_argument('--stride',type=int,default=1); p.add_argument('--no-viewer',action='store_true')
    args=p.parse_args(); cfg=load_config(args.config)
    if (Path(args.frames) / 'rgb.txt').exists():
        sequence=TUMRGBDDataset(args.frames,stride=args.stride,max_frames=args.max_frames)
        paths=[str(sequence.root / frame[1]) for frame in sequence.frames]
        timestamps=[frame[0] for frame in sequence.frames]
    else:
        paths=list_images(args.frames,args.stride,args.max_frames)
        timestamps=list(range(len(paths)))
    if len(paths)<cfg.anchors: raise ValueError('not enough frames for initialization')
    model=Solv3R.from_pretrained(args.checkpoint,device=cfg.device)
    size=load_images(paths[:1]).shape[-2:]
    system=TokenSLAM(model,cfg)
    for i,path in enumerate(paths):
        system.push(load_images([path],size)[0],timestamp=timestamps[i])
        if i%50==0: print(f'frame {i}',flush=True)
    result=system.result(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    system.map.save(out/'token_map.pt')
    names=np.array([Path(p).name for p in paths])
    np.savez_compressed(out/'stream.npz',c2w=result.c2w,c2w_exit=result.c2w_exit,K=result.intrinsics,
                        depth=result.depth,depth_conf=result.depth_conf,names=names,
                        timestamps=np.asarray(timestamps),dense_frame_mask=result.dense_frame_mask,
                        keyframe_ids=np.array(system.latest_keyframes))
    with (out/'trajectory_all.txt').open('w') as f:
        for i,pose in enumerate(result.c2w):
            q=Rotation.from_matrix(pose[:3,:3]).as_quat()
            f.write(' '.join(map(str,[timestamps[i],*pose[:3,3],*q]))+'\n')
    (out/'graph.json').write_text(json.dumps({'nodes': system.latest_keyframes,
        'edges': sorted(system.map.edges)},indent=2)+'\n')
    (out/'solver_log.json').write_text(json.dumps({'frames':system.logs,'cache_rebuilds':system.solver.cache_events},indent=2)+'\n')
    if not args.no_viewer:
        step=max(1,int(np.ceil(len(paths)*size[0]*size[1]/6e6))); ids=list(range(0,len(paths),step))
        imgs=to_u8(load_images([paths[i] for i in ids],size))
        selected=StreamResult(c2w=result.c2w[ids],c2w_exit=result.c2w_exit[ids],
                              intrinsics=result.intrinsics[ids],depth=result.depth[ids],
                              depth_conf=result.depth_conf[ids],dense_frame_mask=result.dense_frame_mask[ids])
        save_stream_viewer(str(out/'stream.html'),imgs,selected,names[ids].tolist(),title=Path(args.frames).name,
                           stats=[f'{len(paths)} frames / {len(system.latest_keyframes)} keyframes'])
    print(f'{len(paths)} frames; {len(system.latest_keyframes)} keyframes')

if __name__=='__main__': main()
