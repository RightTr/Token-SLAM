"""Earlier streaming and graph experiments, retained for reproducibility."""
import csv
import json
import os
import resource
import time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from token_slam.dataloader import load_images
from eval.export import write_ply
from eval.streaming import StreamResult
from eval.viewer import save_stream_viewer
from eval.viewer.pack import stream_export, to_u8
from .frame import Frame, KeyframeDatabase, UniformKeyframeSelector
from .graph import FactorGraph
from .retrieval import RetrievalDatabase
from .solver import GraphSolver
from ..eval.evaluate import save_log, save_trajectory


def run_legacy(args, cfg, model, paths, size):
    db = KeyframeDatabase(); graph = FactorGraph(db, cfg)
    retrieval = RetrievalDatabase(model.net.patch_start_idx)
    adaptive = None if args.adaptive_threshold is None else {'threshold': args.adaptive_threshold, 'metric': args.adaptive_metric}
    solver = GraphSolver(model, db, graph, cfg, adaptive=adaptive, incremental_cache=args.incremental_kv_cache or cfg.system.mode == 'uniform')
    if model.device.type == 'cuda': torch.cuda.reset_peak_memory_stats(model.device)
    records, previous = [], None
    selector = UniformKeyframeSelector(cfg.keyframe.interval)

    def sync():
        if model.device.type == 'cuda': torch.cuda.synchronize(model.device)

    def insert(frame):
        db.append(frame); graph.add_node(frame.frame_id); graph.add_temporal_edges(frame.frame_id)
        if cfg.system.mode == 'graph' and cfg.retrieval.enabled:
            frame.descriptor = retrieval.compute_descriptor(frame.x0)
            excluded = range(max(0, frame.frame_id - cfg.retrieval.temporal_exclusion), frame.frame_id + 1)
            graph.add_retrieval_edges(frame.frame_id, retrieval.query(frame.descriptor, cfg.retrieval.top_k, excluded))
            retrieval.add(frame.frame_id, frame.descriptor)

    for i, path in enumerate(paths):
        frame_start = time.perf_counter()
        if args.skip_ordinary and solver.initialized and not selector.should_insert(i):
            records.append({'frame_id': i, 'keyframe_id': None, 'tracking_valid': None,
                            'tracking_ms': 0., 'mapping_ms': 0., 'pose': None,
                            'end_to_end_ms': (time.perf_counter() - frame_start) * 1000})
            continue
        frame = Frame(i, timestamp=float(i), image=load_images([path], size)[0])
        solver.encode(frame)
        record = {'frame_id': i, 'keyframe_id': None, 'tracking_valid': None,
                  'tracking_ms': 0., 'mapping_ms': 0., 'pose': None}
        if not solver.initialized:
            insert(frame)
            record['keyframe_id'] = frame.frame_id
            records.append(record)
            if len(db) == cfg.solver.anchors:
                sync(); started = time.perf_counter()
                held, active = graph.select_window(frame.frame_id)
                solver.solve(held, active)
                sync(); record['mapping_ms'] = (time.perf_counter() - started) * 1000
                solver.log[-1]['input_frame_id'] = i
                for bootstrap in records:
                    if not torch.isfinite(db[bootstrap['keyframe_id']].T_WC_arrival).all():
                        raise RuntimeError('non-finite bootstrap pose')
                    bootstrap['pose'] = db[bootstrap['keyframe_id']].T_WC_arrival.numpy().copy()
                previous = (frame.z, frame.x0)
                selector.commit(i)
        elif cfg.system.mode != 'uniform':
            insert(frame)
            sync(); started = time.perf_counter()
            held, active = graph.select_window(frame.frame_id)
            solver.solve(held, active)
            sync(); record['mapping_ms'] = (time.perf_counter() - started) * 1000
            solver.log[-1]['input_frame_id'] = i
            record['keyframe_id'] = i
            record['pose'] = frame.T_WC_arrival.numpy().copy()
            records.append(record)
        else:
            sync(); started = time.perf_counter()
            tracking = solver.track(frame, previous)
            sync(); record['tracking_ms'] = (time.perf_counter() - started) * 1000
            record['tracking_valid'] = tracking is not None
            if tracking is not None:
                tracked_z, pose, _ = tracking
                record['pose'] = pose.numpy().copy()
                previous = (tracked_z, frame.x0)
                ref_id = selector.last_id
                record['reference_keyframe_id'] = ref_id
                record['relative_pose'] = np.linalg.inv(db[ref_id].T_WC_arrival.numpy()) @ record['pose']
                if selector.should_insert(i):
                    frame.z = tracked_z
                    insert(frame)
                    sync(); started = time.perf_counter()
                    held, active = graph.select_window(frame.frame_id)
                    solver.solve(held, active)
                    sync(); record['mapping_ms'] = (time.perf_counter() - started) * 1000
                    solver.log[-1]['input_frame_id'] = i
                    record['keyframe_id'] = frame.frame_id
                    record['pose'] = frame.T_WC_arrival.numpy().copy()
                    previous = (frame.z, frame.x0)
                    selector.commit(i)
            records.append(record)
        record['end_to_end_ms'] = (time.perf_counter() - frame_start) * 1000
        if i % 50 == 0:
            print(f'frame {i}: keyframes={len(db)}', flush=True)
    res = solver.result(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    frames = db.get_frames(sorted(db.frames))
    keyframe_paths = [paths[int(frame.timestamp)] for frame in frames]
    with (out / 'keyframes.json').open('w') as f:
        json.dump([{'keyframe_id': frame.frame_id, 'frame_id': int(frame.timestamp)} for frame in frames], f, indent=2)
    with (out / 'frame_log.csv').open('w', newline='') as f:
        columns = ('frame_id', 'keyframe_id', 'tracking_valid', 'tracking_ms', 'mapping_ms', 'end_to_end_ms')
        writer = csv.DictWriter(f, fieldnames=columns); writer.writeheader()
        writer.writerows({key: record[key] for key in columns} for record in records)
    if cfg.evaluation.save_graph: graph.export_graph(out / 'graph.json')
    if cfg.evaluation.save_solver_log: save_log(out / 'solver_log.csv', solver.log)
    if cfg.evaluation.save_trajectory:
        save_trajectory(out / 'trajectory_arrival.txt', frames)
        save_trajectory(out / 'trajectory_latest.txt', frames, False)
        with (out / 'trajectory_all.txt').open('w') as f:
            for record in records:
                if record['pose'] is None: continue
                pose = record['pose']; q = Rotation.from_matrix(pose[:3, :3]).as_quat()
                f.write(' '.join(map(str, [record['frame_id'], *pose[:3, 3], *q])) + '\n')
    with (out / 'trajectory_all_latest.txt').open('w') as f:
        for record in records:
            if record['pose'] is None: continue
            ref = record.get('reference_keyframe_id')
            pose = (db[ref].T_WC.numpy() @ record['relative_pose']) if ref is not None and record['keyframe_id'] is None else (db[record['keyframe_id']].T_WC.numpy() if record['keyframe_id'] is not None else record['pose'])
            q = Rotation.from_matrix(pose[:3, :3]).as_quat()
            f.write(' '.join(map(str, [record['frame_id'], *pose[:3, 3], *q])) + '\n')
    stats = {'frames': len(paths), 'processed_frames': (cfg.solver.anchors + sum(r['tracking_valid'] is not None for r in records)) if args.skip_ordinary else len(paths), 'keyframes': len(db), 'factors': len(graph.edges),
             'tracking_calls': sum(cfg.keyframe.tracking_calls for r in records if r['tracking_valid'] is not None),
             'mapping_calls': sum(row['calls'] for row in solver.log),
             'tracking_view_updates': sum(cfg.keyframe.tracking_calls for r in records if r['tracking_valid'] is not None),
             'mapping_view_updates': sum(row['view_updates'] for row in solver.log),
             'tracking_ms': sum(r['tracking_ms'] for r in records), 'mapping_ms': sum(r['mapping_ms'] for r in records),
             'end_to_end_ms': sum(r['end_to_end_ms'] for r in records),
             'gpu_peak_bytes': torch.cuda.max_memory_allocated(model.device) if model.device.type == 'cuda' else 0,
             'cpu_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             'component_timings_ms': solver.timings,
             'cache': solver.cache_bank.stats() if solver.cache_bank else None}
    with (out / 'summary.json').open('w') as f: json.dump(stats, f, indent=2)
    frame_poses = np.stack([r['pose'] if r['pose'] is not None else np.full((4, 4), np.nan) for r in records])
    np.savez_compressed(out / 'stream.npz', c2w=res.c2w, c2w_exit=res.c2w_exit, K=res.intrinsics,
                        depth=res.depth.astype(np.float16), depth_conf=res.depth_conf.astype(np.float16),
                        names=np.array([os.path.basename(p) for p in keyframe_paths]),
                        frame_c2w=frame_poses, frame_names=np.array([os.path.basename(p) for p in paths]),
                        reference_keyframe_ids=np.array([r.get('reference_keyframe_id', -1) for r in records]),
                        relative_c2w=np.stack([r.get('relative_pose', np.full((4, 4), np.nan)) for r in records]),
                        keyframe_input_ids=np.array([int(frame.timestamp) for frame in frames]))
    def images(indices):
        return torch.cat([to_u8(load_images([keyframe_paths[i] for i in indices[j:j+64]], size)) for j in range(0, len(indices), 64)])
    def select(result, indices):
        return StreamResult(**{k: (v[indices] if isinstance(v, np.ndarray) and len(v) == len(frames) else v)
                              for k in result.__dataclass_fields__ for v in [getattr(result, k)]})
    # Bound peak memory during dense back-projection; geometry remains complete in stream.npz.
    step = max(1, int(np.ceil(len(frames) * size[0] * size[1] / 6e6)))
    idx = list(range(0, len(frames), step)); imgs = images(idx)
    if cfg.evaluation.save_pointcloud:
        arrival = StreamResult(c2w=res.c2w, c2w_exit=res.c2w, intrinsics=res.intrinsics, depth=res.depth, depth_conf=res.depth_conf)
        xyz, rgb = stream_export(imgs, select(arrival, idx), args.keep, False)
        write_ply(str(out / 'map_arrival.ply'), xyz, rgb)
        latest_poses = np.stack([f.T_WC.numpy() for f in frames])
        latest = StreamResult(c2w=latest_poses, c2w_exit=latest_poses,
                              intrinsics=np.stack([f.K.numpy() for f in frames]),
                              depth=np.stack([f.depth.numpy() for f in frames]),
                              depth_conf=np.stack([f.confidence.numpy() for f in frames]))
        xyz, rgb = stream_export(imgs, select(latest, idx), args.keep, False)
        write_ply(str(out / 'map_latest.ply'), xyz, rgb)
    idx = list(range(0, len(frames), max(1, int(np.ceil(len(frames) * size[0] * size[1] / 6e6)))))
    save_stream_viewer(str(out / 'stream.html'), images(idx), select(res, idx), [os.path.basename(keyframe_paths[i]) for i in idx],
                       per_frame=int(np.clip(1_000_000 / len(idx), 300, 8000)), title=os.path.basename(args.frames),
                       stats=[f'{len(frames)} keyframes / {len(paths)} frames', f'{res.ms_per_frame:.0f} ms per keyframe solve'])
    print(f'{len(paths)} frames, {len(frames)} keyframes, {sum(r["tracking_valid"] is False for r in records)} tracking failures')

