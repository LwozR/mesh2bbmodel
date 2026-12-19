"""Shared constants and small geometry helpers.

Units: 1 Blender unit = 1 Minecraft block = 16 px. All converter geometry is in Minecraft pixels.
Axes: Blender (X right, Y back, Z up; front = -Y) maps to Minecraft (x, y up, z; front = -Z).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from mathutils import Matrix

PX_PER_BLOCK = 16.0

# Blender -> Minecraft axis change (det = +1): x_mc = -X_bl, y_mc = Z_bl, z_mc = Y_bl.
M_BL2MC = Matrix(((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)))
M_MC2BL = M_BL2MC.transposed()
M_NP = np.array(M_BL2MC)

ANGLE_STEP = 22.5  # the only element rotation step Java Edition accepts
FACE_NAMES = ("north", "east", "south", "west", "up", "down")

# (axis, sign, Blockbench face name)
DIRECTIONS = [(0, 1, "east"), (0, -1, "west"), (1, 1, "up"), (1, -1, "down"), (2, 1, "south"), (2, -1, "north")]
FACE_AXIS = {name: (axis, sign) for (axis, sign, name) in DIRECTIONS}
# Minecraft default UV orientation per face (seen from outside the texture is upright):
# (u axis, u sign, v axis, v sign)
UV_AXES = {
    "north": (0, -1, 1, -1),
    "south": (0, 1, 1, -1),
    "west": (2, 1, 1, -1),
    "east": (2, -1, 1, -1),
    "up": (0, 1, 2, 1),
    "down": (0, 1, 2, -1),
}
FACE_NORMAL = {name: np.array([(1 if axis == i else 0) * sign for i in range(3)], dtype=float) for (axis, sign, name) in DIRECTIONS}


def log(*args) -> None:
    print("[mesh2bbmodel]", *args, flush=True)


def axis_rot(axis: int, degrees: float) -> np.ndarray:
    """Right-handed rotation matrix about one axis (same sign convention as Blockbench / three.js)."""
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    if abs(degrees % 90.0) < 1e-9:
        c, s = round(c), round(s)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def snap_angle(degrees: float, step: float = ANGLE_STEP) -> float:
    return round(degrees / step) * step


def face_from_normal(n: Sequence[float]) -> str:
    n = np.asarray(n, dtype=float)
    axis = int(np.argmax(np.abs(n)))
    sign = 1 if n[axis] > 0 else -1
    return {(0, 1): "east", (0, -1): "west", (1, 1): "up", (1, -1): "down", (2, 1): "south", (2, -1): "north"}[(axis, sign)]


class Element:
    """A box in bone-local Minecraft px with the list of faces that carry texture.

    `sampling` tells the baker how to find the source surface:
      "voxel" - a greedy-merged voxel face (samples slightly inside the face),
      "ray"   - an analytic box (ring segment, slanted slab, box component),
      "card"  - an alpha card (rays only hit the card's own source triangles).
    """

    def __init__(self, lo, hi, faces, rot=None, origin=None, sampling="ray", density=None, card=None, ray_depth=None):
        self.lo = np.asarray(lo, dtype=float)
        self.hi = np.asarray(hi, dtype=float)
        self.faces: List[str] = list(faces)
        self.rot: Optional[Tuple[int, float]] = rot  # (axis, degrees), |degrees| <= 45, multiple of 22.5
        self.origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
        self.sampling = sampling
        self.density = density  # texels per px, overrides the bone's
        self.card = card  # card key (bone.cards)
        self.ray_depth = ray_depth  # ray search distance, blocks


def box_element(lo, hi, faces, axis: int, angle: float, origin, **kw) -> Element:
    """A box defined in a frame rotated by `angle` degrees about `axis` around `origin` -> Blockbench element.

    Whole 90 degree turns are baked into the box (dimensions swap); the remaining [-45, 45] becomes the element rotation.
    """
    k90 = int(round(angle / 90.0))
    rest = angle - 90.0 * k90
    if rest > 45.0 + 1e-6:
        k90 += 1
        rest -= 90.0
    elif rest < -45.0 - 1e-6:
        k90 -= 1
        rest += 90.0
    R90 = axis_rot(axis, 90.0 * k90)
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    o = np.asarray(origin, float)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    q = o + (corners - o) @ R90.T
    new_faces = [face_from_normal(R90 @ FACE_NORMAL[f]) for f in faces]
    rot = None if abs(rest) < 1e-9 else (axis, round(rest, 4))
    return Element(q.min(0), q.max(0), new_faces, rot, o, **kw)


def face_points(e: Element, face: str, tw: int, th: int, inset: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Texel centres of one face (element rotation applied, bone-local px) and the face normal."""
    axis, sign = FACE_AXIS[face]
    ua, us, va, vs = UV_AXES[face]
    lo, hi = e.lo, e.hi
    plane = hi[axis] if sign > 0 else lo[axis]
    uu = (np.arange(tw) + 0.5) / tw
    vv = (np.arange(th) + 0.5) / th
    UU, VV = np.meshgrid(uu, vv)
    P = np.zeros((th, tw, 3))
    P[:, :, axis] = plane - sign * inset
    P[:, :, ua] = (lo[ua] + (hi[ua] - lo[ua]) * UU) if us > 0 else (hi[ua] - (hi[ua] - lo[ua]) * UU)
    P[:, :, va] = (lo[va] + (hi[va] - lo[va]) * VV) if vs > 0 else (hi[va] - (hi[va] - lo[va]) * VV)
    P = P.reshape(-1, 3)
    n = FACE_NORMAL[face].copy()
    if e.rot is not None:
        R = axis_rot(*e.rot)
        P = e.origin + (P - e.origin) @ R.T
        n = R @ n
    return P, n


def face_size(e: Element, face: str) -> Tuple[float, float]:
    ua, _, va, _ = UV_AXES[face]
    return float(e.hi[ua] - e.lo[ua]), float(e.hi[va] - e.lo[va])


def connected_components(me) -> Tuple[np.ndarray, int]:
    """Connected-component label per vertex of a Blender mesh."""
    n_v = len(me.vertices)
    if n_v == 0:
        return np.zeros(0, dtype=np.int64), 0
    ed = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2)
    parent = list(range(n_v))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in ed:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(n_v)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels, int(labels.max()) + 1


def mesh_vertices_world(obj) -> np.ndarray:
    """Vertex positions in Blender world space (blocks)."""
    me = obj.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    W = np.array(obj.matrix_world)
    return co @ W[:3, :3].T + W[:3, 3]


def world_mc(obj) -> np.ndarray:
    """Vertex positions in Minecraft world px."""
    return (mesh_vertices_world(obj) @ M_NP.T) * PX_PER_BLOCK


def mesh_triangles(me) -> np.ndarray:
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    return tri.reshape(-1, 3)


def lin2srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
