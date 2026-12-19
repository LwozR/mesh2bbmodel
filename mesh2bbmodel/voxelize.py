"""Per-bone voxelization in the bone's local frame, plus slanted-slab extraction.

Each voxel bone's triangles are moved into the bone frame (pivot + rotation), surface-sampled into a grid and the
outside is flood filled from the border, so every enclosed volume becomes solid. Static, unrotated bones at the
global grid size are voxelized in model space and later share one culling grid.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .bones import Bone
from .common import ANGLE_STEP, axis_rot, box_element, log, mesh_triangles, world_mc

SAMPLE_SPACING = 0.34  # triangle sample spacing, in voxels
SLAB_FIT_TOLERANCE = 1.25  # snapped box volume / best-fit box volume


def voxelize(p: np.ndarray, tri: np.ndarray, v: float, origin_snap: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Surface sampling + outside flood fill. Returns (filled[i, j, k], grid origin px)."""
    if len(tri) == 0:
        return np.zeros((1, 1, 1), dtype=bool), np.zeros(3)
    used = p[np.unique(tri)]
    mn = used.min(axis=0)
    mx = used.max(axis=0)
    if origin_snap is not None:
        origin = origin_snap + np.floor((mn - origin_snap) / v) * v - v
    else:
        origin = np.floor(mn / v) * v - v
    dims = np.ceil((mx - origin) / v).astype(int) + 2
    filled = np.zeros(dims, dtype=bool)
    A = (p[tri[:, 0]] - origin) / v
    B = (p[tri[:, 1]] - origin) / v
    C = (p[tri[:, 2]] - origin) / v
    L = np.maximum(np.maximum(np.linalg.norm(B - A, axis=1), np.linalg.norm(C - B, axis=1)), np.linalg.norm(A - C, axis=1))
    n_arr = np.maximum(1, np.ceil(L / SAMPLE_SPACING)).astype(int)
    for n in np.unique(n_arr):
        sel = np.nonzero(n_arr == n)[0]
        ii, jj = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        m = (ii + jj) <= n
        bi = (ii[m] / n).astype(np.float64)
        bj = (jj[m] / n).astype(np.float64)
        chunk = max(1, int(4_000_000 // max(1, len(bi))))
        for s in range(0, len(sel), chunk):
            ss = sel[s:s + chunk]
            a = A[ss][:, None, :]
            ba = (B[ss] - A[ss])[:, None, :]
            ca = (C[ss] - A[ss])[:, None, :]
            pts = a + ba * bi[None, :, None] + ca * bj[None, :, None]
            idx = np.floor(pts.reshape(-1, 3)).astype(int)
            idx = np.clip(idx, 0, dims - 1)
            filled[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    empty = ~filled
    outside = np.zeros_like(filled)
    outside[0, :, :] = empty[0, :, :]
    outside[-1, :, :] = empty[-1, :, :]
    outside[:, 0, :] |= empty[:, 0, :]
    outside[:, -1, :] |= empty[:, -1, :]
    outside[:, :, 0] |= empty[:, :, 0]
    outside[:, :, -1] |= empty[:, :, -1]
    while True:
        grown = outside.copy()
        grown[1:, :, :] |= outside[:-1, :, :]
        grown[:-1, :, :] |= outside[1:, :, :]
        grown[:, 1:, :] |= outside[:, :-1, :]
        grown[:, :-1, :] |= outside[:, 1:, :]
        grown[:, :, 1:] |= outside[:, :, :-1]
        grown[:, :, :-1] |= outside[:, :, 1:]
        grown &= empty
        if (grown == outside).all():
            break
        outside = grown
    return ~outside, origin


def despeckle(filled: np.ndarray) -> np.ndarray:
    """Remove voxels that have no face neighbour."""
    pad = np.pad(filled, 1)
    count = np.zeros(filled.shape, dtype=np.int8)
    for axis in range(3):
        for sign in (-1, 1):
            count += np.roll(pad, sign, axis=axis)[1:-1, 1:-1, 1:-1]
    return filled & ~(count <= 0)


def bone_points(b: Bone) -> np.ndarray:
    """Vertex positions in the frame the bone is voxelized in (model px for global-grid bones, else bone-local)."""
    P = world_mc(b.obj)
    return P if b.global_grid else b.to_local(P)


def fit_snapped_box(Q: np.ndarray):
    """Best box for a point cloud whose frame is a single-axis rotation by a multiple of 22.5 degrees.

    Returns (volume, axis, angle, lo, hi, centre) for the snapped frame and the volume of the free (PCA) box.
    """
    m = Q.mean(0)
    C = Q - m
    floor = 0.05
    _, _, vt = np.linalg.svd(C, full_matrices=False)
    ext = np.ptp(C @ vt.T, axis=0)
    ref = float(np.prod(np.maximum(ext, floor)))
    best = None
    angles = [0.0]
    for k in range(1, 5):
        angles += [k * ANGLE_STEP, -k * ANGLE_STEP]
    for axis in range(3):
        for t in angles:
            if t == -90.0:
                continue
            R = axis_rot(axis, t)
            Qb = C @ R
            lo, hi = Qb.min(0), Qb.max(0)
            vol = float(np.prod(np.maximum(hi - lo, floor)))
            if best is None or vol < best[0] * (1.0 - 1e-6):
                best = (vol, axis, t, lo, hi, m)
    return best, ref


def split_slanted(b: Bone, attribute: str) -> None:
    """Faces tagged with an integer FACE attribute (> 0, one id per slab) become one rotated flat element each,
    when the slab fits a single-axis rotation by a multiple of 22.5 degrees. Their triangles are then left out of
    voxelization. Slabs that do not fit stay voxels."""
    me = b.obj.data
    at = me.attributes.get(attribute)
    b.slanted = []
    b.slant_mask = None
    if at is None or at.domain != "FACE" or at.data_type not in ("INT", "INT8", "BOOLEAN"):
        return
    fv = np.empty(len(me.polygons), dtype=np.int32)
    if at.data_type == "BOOLEAN":
        bv = np.empty(len(me.polygons), dtype=bool)
        at.data.foreach_get("value", bv)
        fv[:] = bv
    else:
        at.data.foreach_get("value", fv)
    if not (fv > 0).any():
        return
    me.calc_loop_triangles()
    tp = np.empty(len(me.loop_triangles), dtype=np.int32)
    me.loop_triangles.foreach_get("polygon_index", tp)
    tv = mesh_triangles(me)
    P = bone_points(b)
    tri_id = fv[tp]
    mask = np.zeros(len(tp), dtype=bool)
    rejected = 0
    for sid in np.unique(tri_id[tri_id > 0]):
        sel = tri_id == sid
        Q = P[np.unique(tv[sel])]
        if len(Q) < 4:
            rejected += 1
            continue
        (vol, axis, t, lo, hi, m), ref = fit_snapped_box(Q)
        if vol > SLAB_FIT_TOLERANCE * ref + 1e-6:
            rejected += 1
            continue
        b.slanted.append(box_element(m + lo, m + hi, ["east", "west", "up", "down", "south", "north"], axis, t, m,
                                     sampling="ray", ray_depth=0.03))
        mask |= sel
    b.slant_mask = mask if mask.any() else None
    log(f"  {b.name}: {len(b.slanted)} slanted slab(s), {rejected} left as voxels")


def voxelize_bone(b: Bone, ground_cull: bool) -> None:
    P = bone_points(b)
    tri = mesh_triangles(b.obj.data)
    if b.slant_mask is not None:
        tri = tri[~b.slant_mask]
    d, origin = voxelize(P, tri, b.voxel_px, origin_snap=np.zeros(3))
    if b.s["despeckle"] or b.voxel_px > b.base_voxel_px:
        d = despeckle(d)
    if ground_cull and b.global_grid:
        y_bottom = origin[1] + np.arange(d.shape[1]) * b.voxel_px
        d[:, y_bottom < -0.01, :] = False
    b.filled = d
    b.vox_origin = origin


def _slices(b: Bone, mn: np.ndarray, grid: float):
    off = np.round((b.vox_origin - mn) / grid).astype(int)
    s = b.filled.shape
    return (slice(off[0], off[0] + s[0]), slice(off[1], off[1] + s[1]), slice(off[2], off[2] + s[2]))


def build_global_grid(bones: List[Bone], grid: float) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Shared occupancy grid of the static bones. Emissive static voxels are carved out of the other static bones,
    so a glowing inlay is not hidden inside the stone around it."""
    glb = [b for b in bones if b.global_grid and b.filled is not None]
    if not glb:
        return None, np.zeros(3)
    mn = np.min([b.vox_origin for b in glb], axis=0)
    mx = np.max([b.vox_origin + np.array(b.filled.shape) * grid for b in glb], axis=0)
    dims = np.ceil((mx - mn) / grid).astype(int) + 2
    G = np.zeros(dims, dtype=bool)
    glow = np.zeros(dims, dtype=bool)
    for b in glb:
        if b.emissive:
            glow[_slices(b, mn, grid)] |= b.filled
    for b in glb:
        if not b.emissive:
            b.filled &= ~glow[_slices(b, mn, grid)]
    for b in glb:
        G[_slices(b, mn, grid)] |= b.filled
    return G, mn


def voxelize_all(bones: List[Bone], cfg: dict) -> Tuple[Optional[np.ndarray], np.ndarray]:
    for b in bones:
        if b.mode == "voxel":
            split_slanted(b, cfg["slant_attribute"])
            voxelize_bone(b, cfg["ground_cull"])
            log(f"  {b.name}: voxel {b.voxel_px} px, grid {tuple(b.filled.shape)}, "
                f"{'global' if b.global_grid else 'local'} frame")
    return build_global_grid(bones, float(cfg["global_grid_px"]))

