"""Visible voxel faces, greedy-merged into rectangles; each rectangle becomes a zero-thickness one-face element."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .bones import Bone
from .common import DIRECTIONS, Element


def greedy_rects(open_faces: np.ndarray, axis: int) -> List[Tuple[int, int, int, int, int]]:
    """Merge the True cells of each slice perpendicular to `axis` into rectangles: (slice, i, j, h, w)."""
    out = []
    slices = np.nonzero(open_faces.any(axis=tuple(a for a in range(3) if a != axis)))[0]
    for k in slices:
        sl = [slice(None)] * 3
        sl[axis] = k
        m = open_faces[tuple(sl)].copy()
        rows = np.nonzero(m.any(axis=1))[0]
        for i in rows:
            j = 0
            n_cols = m.shape[1]
            row = m[i]
            while True:
                hit = np.nonzero(row[j:])[0]
                if len(hit) == 0:
                    break
                j = j + int(hit[0])
                w = 1
                while j + w < n_cols and row[j + w]:
                    w += 1
                h = 1
                while i + h < m.shape[0] and m[i + h, j:j + w].all():
                    h += 1
                m[i:i + h, j:j + w] = False
                out.append((int(k), int(i), int(j), int(h), int(w)))
                j += w
    return out


def extract_faces(bones: List[Bone], G: Optional[np.ndarray], G_origin: np.ndarray, grid: float, ground_cull: bool) -> None:
    """Visible faces of each voxel bone. Every bone culls against itself; global-grid bones also cull against the
    shared static grid (faces touching another static bone's voxels are hidden), and with `ground_cull` their
    down faces at y = 0 are dropped."""
    for b in bones:
        if b.mode != "voxel":
            continue
        b.rects = []
        d = b.filled
        if d is None or not d.any():
            continue
        for axis, sign, name in DIRECTIONS:
            neighbour = np.zeros_like(d)
            sl_a = [slice(None)] * 3
            sl_b = [slice(None)] * 3
            if sign > 0:
                sl_a[axis] = slice(0, -1)
                sl_b[axis] = slice(1, None)
            else:
                sl_a[axis] = slice(1, None)
                sl_b[axis] = slice(0, -1)
            neighbour[tuple(sl_a)] = d[tuple(sl_b)]
            open_faces = d & ~neighbour
            if name == "down" and ground_cull and b.global_grid:
                y_bottom = b.vox_origin[1] + np.arange(d.shape[1]) * b.voxel_px
                open_faces[:, y_bottom <= 0.01, :] = False
            if b.global_grid and G is not None:
                off = np.round((b.vox_origin - G_origin) / grid).astype(int)
                gi = np.nonzero(open_faces)
                gx = gi[0] + off[0] + (sign if axis == 0 else 0)
                gy = gi[1] + off[1] + (sign if axis == 1 else 0)
                gz = gi[2] + off[2] + (sign if axis == 2 else 0)
                sh = G.shape
                inside = (gx >= 0) & (gy >= 0) & (gz >= 0) & (gx < sh[0]) & (gy < sh[1]) & (gz < sh[2])
                hidden = np.zeros(len(gx), dtype=bool)
                hidden[inside] = G[gx[inside], gy[inside], gz[inside]]
                open_faces[gi[0][hidden], gi[1][hidden], gi[2][hidden]] = False
            for (kk, i, j, h, w) in greedy_rects(open_faces, axis):
                b.rects.append((axis, sign, name, kk, i, j, h, w))


def rect_to_element(b: Bone, r: tuple) -> Element:
    axis, sign, name, k, i, j, h, w = r
    others = [a for a in range(3) if a != axis]
    v = b.voxel_px
    lo = np.zeros(3)
    hi = np.zeros(3)
    plane = b.vox_origin[axis] + (k + (1 if sign > 0 else 0)) * v
    lo[axis] = hi[axis] = plane
    lo[others[0]] = b.vox_origin[others[0]] + i * v
    hi[others[0]] = b.vox_origin[others[0]] + (i + h) * v
    lo[others[1]] = b.vox_origin[others[1]] + j * v
    hi[others[1]] = b.vox_origin[others[1]] + (j + w) * v
    return Element(lo, hi, [name], sampling="voxel")
