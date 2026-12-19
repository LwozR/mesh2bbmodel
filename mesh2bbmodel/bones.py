"""Bones: one Blender mesh object becomes one Blockbench group (ModelEngine bone).

The bone pivot is the object origin and the bone frame is the object's world rotation. Card bones re-orient
their frame to the card plane; 32-sided rings add a virtual child bone turned 11.25 degrees.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from mathutils import Matrix, Vector

from .common import M_BL2MC, M_MC2BL, PX_PER_BLOCK, Element


class Bone:
    def __init__(self, name: str, obj, settings: dict, parent: str, pivot_bl: Vector, R_bl: Matrix,
                 virtual: bool = False, grid_px: float = 1.0, emissive_suffix: str = ""):
        self.name = name
        self.obj = obj  # working copy (modifiers applied)
        self.s = settings
        self.parent = parent
        self.virtual = virtual
        self.pivot_bl = pivot_bl.copy()
        self.set_frame(R_bl)
        self.pivot_mc = (M_BL2MC @ self.pivot_bl) * PX_PER_BLOCK
        self.mode: str = settings["mode"]
        self.emissive: bool = bool(settings["emissive"]) or bool(emissive_suffix and name.endswith(emissive_suffix))
        self.base_voxel_px = float(settings["voxel_px"])
        self.voxel_px = self.base_voxel_px
        self.density = float(settings["texel_density"]) / PX_PER_BLOCK  # texels per px
        self.texture: str = str(settings["texture"])
        self.static: bool = bool(settings["static"])
        self.grid_px = grid_px
        self.chain_unrotated = not self.rotated  # set properly by compute_transforms
        # results
        self.filled: Optional[np.ndarray] = None
        self.vox_origin: Optional[np.ndarray] = None
        self.rects: List[tuple] = []
        self.special: List[Element] = []  # ring / card / box elements; voxel bones: final element list
        self.slanted: List[Element] = []
        self.slant_mask: Optional[np.ndarray] = None
        self.cards: Dict[int, np.ndarray] = {}  # card key -> source triangle indices
        self.json_elements: List[dict] = []
        self.o_g: Optional[Vector] = None
        self.r_g: Optional[Matrix] = None

    def set_frame(self, R_bl: Matrix) -> None:
        self.R_bl = R_bl
        self.rotated = any(abs(R_bl[i][j] - (1.0 if i == j else 0.0)) > 1e-5 for i in range(3) for j in range(3))
        self.R_mc = M_BL2MC @ R_bl @ M_MC2BL

    @property
    def global_grid(self) -> bool:
        """Static, unrotated voxel bones at the global grid size share one culling grid in model space."""
        return (self.mode == "voxel" and self.static and self.chain_unrotated
                and abs(self.voxel_px - self.grid_px) < 1e-9)

    def face_count(self) -> int:
        if self.mode == "voxel" and not self.special:
            return len(self.rects) + sum(len(e.faces) for e in self.slanted)
        return sum(len(e.faces) for e in self.special)

    def triangles(self) -> int:
        return 2 * self.face_count()

    def to_local(self, P_mc: np.ndarray) -> np.ndarray:
        """Minecraft world px -> bone-local px (pivot at 0, bone axes)."""
        return (P_mc - np.array(self.pivot_mc)) @ np.array(self.R_mc)


def compute_transforms(bones: List[Bone]) -> None:
    """Blockbench group origin (o_g) and rotation relative to the parent (r_g), along the parent chain."""
    by_name = {b.name: b for b in bones}
    done: Dict[str, Tuple[Matrix, Vector, bool]] = {}

    def solve(b: Bone) -> Tuple[Matrix, Vector, bool]:
        if b.name in done:
            return done[b.name]
        if b.parent and b.parent in by_name:
            A_p, b_p, unrot_p = solve(by_name[b.parent])
        else:
            A_p, b_p, unrot_p = Matrix.Identity(3), Vector((0.0, 0.0, 0.0)), True
        W_g = b.R_mc
        P_g = Vector(b.pivot_mc)
        b.r_g = A_p.transposed() @ W_g
        b.o_g = A_p.transposed() @ (P_g - b_p)
        b.chain_unrotated = unrot_p and not b.rotated
        done[b.name] = (W_g, P_g - W_g @ b.o_g, b.chain_unrotated)
        return done[b.name]

    for b in bones:
        solve(b)
