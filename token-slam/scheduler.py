"""Per-view state-change measurements for adaptive scheduling experiments."""
import torch


@torch.no_grad()
def compute_view_residual(z_old, z_new, eps=1e-9):
    """Relative FP32 L2 change for each view in tensors shaped (views, tokens, channels)."""
    if z_old.shape != z_new.shape or z_old.ndim != 3 or z_old.shape[1] == 0:
        raise ValueError('expected matching nonempty (views, tokens, channels) tensors')
    old = z_old.float().flatten(1)
    new = z_new.float().flatten(1)
    return torch.linalg.vector_norm(new - old, dim=1) / torch.linalg.vector_norm(old, dim=1).clamp_min(eps)


@torch.no_grad()
def solve_adaptive_cached(model, z, ctx, held_count, calls, threshold, min_calls=2, stable_steps=2,
                          initial_cache=None, cache_builder=None, metric='camera'):
    """Freeze locally stable rows, rebuilding held KV only when the active set changes.

    All rows are reconsidered on the next streaming window. Refresh and anchor
    initialization are handled separately by the caller.
    """
    if held_count < 1 or held_count >= len(z):
        raise ValueError('adaptive cached solve needs both held and active views')
    if min_calls < 1 or stable_steps < 1 or threshold < 0:
        raise ValueError('invalid adaptive convergence settings')
    if metric not in ('all', 'camera'):
        raise ValueError("adaptive metric must be 'all' or 'camera'")
    held = list(range(held_count))
    active = list(range(held_count, len(z)))
    counts = {i: 0 for i in active}
    stable = {i: 0 for i in active}
    rebuilds = 0
    cache = initial_cache
    for _ in range(calls):
        if not active:
            break
        if cache is None:
            cache = cache_builder(held, z, ctx) if cache_builder else model.cache(z[held], ctx.subset(held))
            rebuilds += 1
        previous = z[active]
        proposed = model.step_cached(previous, ctx.subset(active), cache)
        old_metric = previous[:, :1] if metric == 'camera' else previous
        new_metric = proposed[:, :1] if metric == 'camera' else proposed
        residual = compute_view_residual(old_metric, new_metric).tolist()
        z[active] = proposed
        frozen = []
        for row, value in zip(active, residual):
            counts[row] += 1
            stable[row] = stable[row] + 1 if value < threshold else 0
            if counts[row] >= min_calls and stable[row] >= stable_steps:
                frozen.append(row)
        if frozen:
            held.extend(frozen)
            active = [row for row in active if row not in frozen]
            cache = None
    return z, counts, rebuilds
