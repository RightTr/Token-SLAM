"""Train only the four SpatialCondition modules. Run with: python -m train.train_condition --config config/train_condition.yaml"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
import yaml
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from token_slam.solv3r_star.model import Solv3R, autocast
from token_slam.dataloader import GeometryEpisodes
from train.losses import episode_targets, pose_distance, predicted_poses, stage1_loss


def device_batch(batch, device):
    return {key: value[0].to(device) for key, value in batch.items()}


def episode(model, batch, cfg):
    n_old = cfg["history_views"]
    calls = random.choices(cfg["history_calls"], cfg["history_probabilities"])[0]
    with torch.no_grad():
        ctx_old = model.encode(batch["images"][:n_old])
        z_old = model.solve(ctx_old, calls)
        old = model.decode(z_old, ctx_old)
        z_init, ctx = model.add_views(z_old, ctx_old, batch["images"][n_old:])
        baseline = model.decode(model.solve(ctx, cfg["conditional_calls"], z=z_init.clone()), ctx)
        target_poses, target_depth = episode_targets(batch, old, n_old)
    return ctx, z_init, z_init.detach().clone(), old, baseline, target_poses, target_depth


def conditioned(model, ctx, z_init, z_prior, mode, cfg, checkpointing, projection_swap=False):
    mask = z_init.new_zeros(z_init.shape[0])
    mask[:cfg["history_views"]] = 1
    pose_mask, depth_mask = (mask, None) if mode == "pose" else (None, mask)
    if not checkpointing and not projection_swap:
        z = model.solve(ctx, cfg["conditional_calls"], z=z_init.clone(), z_prior=z_prior,
                        pose_mask=pose_mask, depth_mask=depth_mask)
    else:
        with autocast():
            modulation = model.prepare_condition(z_prior, pose_mask, depth_mask, projection_swap)
            z = z_init.clone()
            for _ in range(cfg["conditional_calls"]):
                if checkpointing:
                    z = checkpoint(lambda state: model.step(state, ctx, modulation), z, use_reentrant=False)
                else:
                    z = model.step(z, ctx, modulation)
    return model.decode(z, ctx)


def metrics(pred, old, target_poses, target_depth, valid, n_old):
    pose = predicted_poses(pred)
    old_pose = predicted_poses(old)
    depth = pred["depth"][..., 0].float()
    old_depth = old["depth"][..., 0].float()
    depth_gt = (depth.clamp_min(1e-6).log() - target_depth.clamp_min(1e-6).log()).abs()
    depth_gt = (depth_gt * valid).sum() / valid.sum().clamp_min(1)
    preserve_depth = (depth[:n_old].clamp_min(1e-6).log()
                      - old_depth.clamp_min(1e-6).log()).abs().mean()
    return dict(pose_change=pose_distance(pose[:n_old], old_pose).mean(),
                depth_change=preserve_depth,
                pose_gt=pose_distance(pose, target_poses).mean(), depth_gt=depth_gt)


def train_step(model, batch, cfg):
    ctx, z_init, z_prior, old, baseline, target_poses, target_depth = episode(model, batch, cfg)
    report = {f"baseline/{key}": value.item() for key, value in
              metrics(baseline, old, target_poses, target_depth, batch["valid_mask"], cfg["history_views"]).items()}
    for mode in ("pose", "depth"):
        pred = conditioned(model, ctx, z_init, z_prior, mode, cfg, cfg["gradient_checkpointing"])
        loss, terms = stage1_loss(mode, pred, old, batch, target_poses, target_depth,
                                  cfg["history_views"], cfg["loss_weights"][mode])
        (loss / cfg["accumulation"]).backward()
        report[f"{mode}/loss"] = loss.detach().item()
        report.update({f"{mode}/{key}": value.item() for key, value in terms.items()})
        report.update({f"{mode}/{key}": value.detach().item() for key, value in
                       metrics(pred, old, target_poses, target_depth, batch["valid_mask"], cfg["history_views"]).items()})
        del pred, loss
    return report


@torch.no_grad()
def validate(model, loader, cfg, limit):
    totals, counts = {}, {}
    for index, raw in enumerate(loader):
        if index == limit:
            break
        batch = device_batch(raw, model.device)
        ctx, z_init, z_prior, old, baseline, target_poses, target_depth = episode(model, batch, cfg)
        predictions = {"baseline": baseline,
                       "pose": conditioned(model, ctx, z_init, z_prior, "pose", cfg, False),
                       "depth": conditioned(model, ctx, z_init, z_prior, "depth", cfg, False)}
        if index < cfg["ablation_batches"]:
            n_old = cfg["history_views"]
            wrong = z_prior.clone()
            wrong[:n_old] = wrong[:n_old].roll(1, 0)
            for mode in ("pose", "depth"):
                predictions[f"{mode}_zero"] = conditioned(model, ctx, z_init, z_prior * 0, mode, cfg, False)
                predictions[f"{mode}_wrong"] = conditioned(model, ctx, z_init, wrong, mode, cfg, False)
                predictions[f"{mode}_swap"] = conditioned(model, ctx, z_init, z_prior, mode, cfg, False, True)
        for name, pred in predictions.items():
            for key, value in metrics(pred, old, target_poses, target_depth,
                                      batch["valid_mask"], cfg["history_views"]).items():
                label = f"{name}/{key}"
                totals[label] = totals.get(label, 0.0) + value.item()
                counts[label] = counts.get(label, 0) + 1
    return {key: value / counts[key] for key, value in totals.items()}


def save_checkpoint(path, model, optimizer, scheduler, step, cfg):
    conditions = {key: value.detach().cpu() for key, value in model.state_dict().items()
                  if "_condition." in key}
    torch.save(dict(step=step, conditions=conditions, optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), config=cfg), path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/train_condition.yaml")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    model = Solv3R.from_pretrained(cfg.get("checkpoint"), device=cfg["device"])
    train_data = GeometryEpisodes(cfg["train_manifest"], cfg["history_views"] + cfg["new_views"],
                                  tuple(cfg["image_size"]), tuple(cfg["strides"]))
    if len(train_data) == 0:
        raise ValueError("training manifest has no complete episodes")
    loader = DataLoader(train_data, batch_size=1, shuffle=True, num_workers=cfg["workers"])
    val_loader = None
    if cfg.get("val_manifest"):
        val_data = GeometryEpisodes(cfg["val_manifest"], cfg["history_views"] + cfg["new_views"],
                                    tuple(cfg["image_size"]), tuple(cfg["strides"]))
        val_loader = DataLoader(val_data, batch_size=1, num_workers=cfg["workers"])
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    warmup = cfg["warmup_steps"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1., (step + 1) / max(1, warmup)))
    start_step = 1
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["conditions"], strict=False)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_step = saved["step"] + 1
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    iterator = iter(loader)
    optimizer.zero_grad(set_to_none=True)
    for step in range(start_step, cfg["total_steps"] + 1):
        for _ in range(cfg["accumulation"]):
            try:
                raw = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                raw = next(iterator)
            report = train_step(model, device_batch(raw, model.device), cfg)
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), cfg["grad_clip"])
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if step % cfg["log_interval"] == 0:
            print(step, report, flush=True)
        if step % cfg["validation_interval"] == 0:
            if val_loader is not None:
                print("validation", step, validate(model, val_loader, cfg, cfg["validation_batches"]), flush=True)
            save_checkpoint(out / f"condition_{step:06d}.pt", model, optimizer, scheduler, step, cfg)
    save_checkpoint(out / "condition_final.pt", model, optimizer, scheduler, cfg["total_steps"], cfg)


if __name__ == "__main__":
    main()
