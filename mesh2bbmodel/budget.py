"""Triangle budget: triangles = 2 x textured faces. Voxel bones are coarsened step by step until the model fits."""

from __future__ import annotations

from typing import Callable, List

from .common import log

STEPS = (1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0)
MIN_GAIN = 0.02  # a step must remove at least this share of the excess triangles to be kept (first pass)


def total_triangles(bones) -> int:
    return sum(b.triangles() for b in bones)


def fit_budget(bones: List, budget: int, rebuild: Callable[[List], None]) -> bool:
    """1. Bones with their own `max_triangles` are coarsened until they fit it.
    2. While the model is over `budget`, coarsen the tier with the lowest `coarsen_priority`, then the next tier.
       First pass: a step that removes almost nothing (e.g. a tiny bone, or a static bone that loses shared-grid
       culling when it leaves the grid size) is undone and the next tier gets its turn.
       Second pass, only if still over budget: every step is kept.
    Bones with `coarsen: false` never change. Returns True if the model fits."""
    flexible = [b for b in bones if b.mode == "voxel" and b.s["coarsen"] and not b.virtual]

    for b in flexible:
        cap = int(b.s["max_triangles"])
        if cap <= 0:
            continue
        for f in STEPS:
            if b.triangles() <= cap:
                break
            b.voxel_px = b.base_voxel_px * f
            rebuild([b])
            log(f"  {b.name}: {b.triangles()} triangles (own cap {cap}), voxel x{f}")

    tiers = sorted({int(b.s["coarsen_priority"]) for b in flexible})
    for strict in (True, False):
        for prio in tiers:
            tier = [b for b in flexible if int(b.s["coarsen_priority"]) == prio]
            for f in STEPS:
                before = total_triangles(bones)
                if before <= budget:
                    break
                changed = [b for b in tier if b.voxel_px < b.base_voxel_px * f - 1e-9]
                if not changed:
                    continue
                previous = {b.name: b.voxel_px for b in changed}
                for b in changed:
                    b.voxel_px = b.base_voxel_px * f
                rebuild(changed)
                after = total_triangles(bones)
                if strict and before - after < MIN_GAIN * (before - budget):
                    for b in changed:
                        b.voxel_px = previous[b.name]
                    rebuild(changed)
                    log(f"{before} triangles > budget {budget}: priority {prio} voxels x{f} only gives {after}; "
                        f"kept as is, trying the next tier")
                    break
                log(f"{before} -> {after} triangles (budget {budget}): priority {prio} voxels x{f} "
                    f"({', '.join(b.name for b in changed)})")
        if total_triangles(bones) <= budget:
            break
    total = total_triangles(bones)
    ok = total <= budget
    log(f"budget: {total} / {budget} triangles{'' if ok else '  (OVER BUDGET)'}")
    return ok
