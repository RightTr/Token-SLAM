"""Run single-threaded graph-managed Solv3R streaming on a folder or video."""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parent
THIRD_PARTY = ROOT / 'third-party' / 'solv3r'
sys.path.insert(0, str(ROOT))
if THIRD_PARTY.is_dir():
    sys.path.insert(0, str(THIRD_PARTY))
from solv3r import PRESETS, Solv3R, list_images, load_images
from solv3r.export import write_ply
from solv3r.streaming import StreamResult
from solv3r.viewer import save_stream_viewer
from solv3r.viewer.pack import stream_export, to_u8
core = importlib.import_module('solv3r-slam')
evaluate = importlib.import_module('solv3r-slam.evaluate')
load_config = core.load_config
save_trajectory = evaluate.save_trajectory

def run_graph_only(args, cfg, model, paths, size):
    if len(paths) < PRESETS[args.preset].anchors:
        raise ValueError('not enough frames for the selected streaming preset')
    def progress(i):
        if i % 50 == 0: print(f'frame {i}', flush=True)
    bank = importlib.import_module('solv3r-slam.state_bank').StreamingStateBank() if args.save_states else None
    result, manager, graph_seconds = core.run_graph_only(
        model, paths, size, cfg.keyframe.interval, cfg, args.preset, progress, state_bank=bank)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    frames = manager.keyframes.get_frames(manager.graph.get_unique_frame_ids())
    if any(f.T_WC_arrival is None for f in frames):
        raise RuntimeError('missing keyframe arrival pose')
    manager.graph.export_graph(out / 'graph.json')
    if bank is not None:
        bank.save(out / 'state_bank.pt', manager.graph)
    with (out / 'keyframes.json').open('w') as f:
        json.dump([{'frame_id': frame.frame_id} for frame in frames], f, indent=2)
    save_trajectory(out / 'trajectory_keyframes.txt', frames)
    with (out / 'trajectory_all.txt').open('w') as f:
        for i, pose in enumerate(result.c2w):
            q = Rotation.from_matrix(pose[:3, :3]).as_quat()
            f.write(' '.join(map(str, [i, *pose[:3, 3], *q])) + '\n')
    np.savez_compressed(out / 'stream.npz', c2w=result.c2w, c2w_exit=result.c2w_exit,
                        K=result.intrinsics, depth=result.depth.astype(np.float16),
                        depth_conf=result.depth_conf.astype(np.float16),
                        names=np.array([os.path.basename(path) for path in paths]),
                        keyframe_ids=np.array([frame.frame_id for frame in frames]),
                        refreshed=np.asarray(result.refreshed, dtype=bool))
    with (out / 'summary.json').open('w') as f:
        json.dump({'frames': len(paths), 'keyframes': len(frames),
                   'factors': len(manager.graph.edges), 'preset': args.preset,
                   'solver_ms_per_frame': result.ms_per_frame, 'refreshes': sum(result.refreshed),
                   'graph_bookkeeping_ms': graph_seconds * 1000}, f, indent=2)
    # Bound dense projection memory while retaining complete arrays in stream.npz.
    step = max(1, int(np.ceil(len(paths) * size[0] * size[1] / 6e6)))
    ids = list(range(0, len(paths), step))
    imgs = to_u8(load_images([paths[i] for i in ids], size))
    selected = StreamResult(**{key: (value[ids] if isinstance(value, np.ndarray) and len(value) == len(paths) else value)
                               for key in result.__dataclass_fields__ for value in [getattr(result, key)]})
    if cfg.evaluation.save_pointcloud:
        xyz, rgb = stream_export(imgs, selected, args.keep, False)
        write_ply(str(out / 'map_arrival.ply'), xyz, rgb)
    save_stream_viewer(str(out / 'stream.html'), imgs, selected,
                       [os.path.basename(paths[i]) for i in ids],
                       per_frame=int(np.clip(1_000_000 / len(ids), 300, 8000)),
                       title=os.path.basename(args.frames),
                       stats=[f'{len(paths)} frames / {len(frames)} keyframes'])
    print(f'{len(paths)} frames, {len(frames)} keyframes, {len(manager.graph.edges)} factors')

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--frames', required=True)
    ap.add_argument('--config', default=None, help='YAML configuration (default: config/base.yaml)')
    ap.add_argument('--mode', choices=('graph-only', 'temporal', 'graph', 'uniform'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--checkpoint')
    ap.add_argument('--preset', choices=tuple(PRESETS), default='S4', help='upstream StreamingSolver preset')
    ap.add_argument('--save-states', action='store_true', help='retain graph keyframe and anchor neural states')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--max-frames', type=int)
    ap.add_argument('--skip-ordinary', action='store_true', help='uniform control: only process anchors and scheduled keyframes')
    ap.add_argument('--keep', type=float, default=1.)
    ap.add_argument('--calls', type=int, default=None, help='solver calls per window (default: YAML)')
    ap.add_argument('--keyframe-interval', '--keyframe-stride', type=int, default=None, help='input frames between keyframes')
    ap.add_argument('--adaptive-threshold', type=float, default=None,
                    help='experimental per-view freeze threshold; disabled by default')
    ap.add_argument('--adaptive-metric', choices=('all', 'camera'), default='camera',
                    help='tokens used for the experimental convergence test')
    ap.add_argument('--incremental-kv-cache', action='store_true',
                    help='experimental per-view held cache with exact held RMS recomputation')
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.mode:
        cfg.system.mode = args.mode
        if args.mode == "graph": cfg.retrieval.enabled = True
    if args.calls is not None: cfg.solver.calls = args.calls
    if args.keyframe_interval is not None: cfg.keyframe.interval = args.keyframe_interval
    if cfg.system.mode == 'graph-only' and (args.calls is not None or args.adaptive_threshold is not None or args.incremental_kv_cache):
        raise ValueError('graph-only uses the upstream preset; solver overrides require a legacy mode')
    if args.save_states and cfg.system.mode != 'graph-only':
        raise ValueError('--save-states requires graph-only mode')
    if args.skip_ordinary and cfg.system.mode != 'uniform':
        raise ValueError('--skip-ordinary requires uniform mode')
    if cfg.system.mode == 'uniform':
        cfg.retrieval.enabled = False
        cfg.solver.refresh.enabled = False
    cfg.validate()
    model = Solv3R.from_pretrained(args.checkpoint, device=cfg.system.device)
    paths = list_images(args.frames, args.stride, args.max_frames)
    if len(paths) < cfg.solver.anchors: raise ValueError('not enough frames for anchors')
    size = load_images(paths[:1]).shape[-2:]
    if cfg.system.mode == 'graph-only':
        return run_graph_only(args, cfg, model, paths, size)
    legacy = importlib.import_module('solv3r-slam.legacy')
    return legacy.run_legacy(args, cfg, model, paths, size)

if __name__ == '__main__': main()
