"""Analytic rings (bands around the bone's y axis) and box components.

A ring is rebuilt as a regular polygon of boxes. With 16 segments every segment sits on the ring bone at a multiple
of 22.5 degrees. With 32 segments the odd segments go to a virtual child bone turned 11.25 degrees, so every element
rotation stays a multiple of 22.5.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from .bones import Bone
from .common import FACE_NORMAL, axis_rot, box_element, connected_components, world_mc


def ring_elements(band: Bone, offset: Optional[Bone], n_seg: int) -> Dict[str, float]:
    """Build the band from its source radii and height. Returns the band extents (used to hide box faces)."""
    P = band.to_local(world_mc(band.obj))
    r = np.hypot(P[:, 0], P[:, 2])
    r_in, r_out = float(r.min()), float(r.max())
    y0, y1 = float(P[:, 1].min()), float(P[:, 1].max())
    half = math.pi / n_seg
    a_out = r_out * (1.0 + math.cos(half)) * 0.5
    a_in = r_in * (1.0 + math.cos(half)) * 0.5
    seg_len = 2.0 * a_out * math.tan(half) + 0.02
    step = 360.0 / n_seg
    band.special = []
    if offset is not None:
        offset.special = []
    for i in range(n_seg):
        angle = i * step
        if offset is not None and i % 2 == 1:
            target, local_angle, shrink = offset, angle - step, 0.015
        else:
            target, local_angle, shrink = band, angle, 0.0
        if abs((local_angle / 22.5) - round(local_angle / 22.5)) > 1e-6:
            raise RuntimeError(f"ring segment angle is not a multiple of 22.5: {local_angle}")
        lo = (a_in + shrink, y0 + shrink, -seg_len / 2.0)
        hi = (a_out - shrink, y1 - shrink, seg_len / 2.0)
        target.special.append(box_element(lo, hi, ["east", "west", "up", "down"], 1, local_angle, (0.0, 0.0, 0.0),
                                          sampling="ray", ray_depth=0.03))
    return {"r_in": r_in, "r_out": r_out, "y0": y0, "y1": y1, "n_seg": n_seg}


def box_components(b: Bone, band: Optional[Dict[str, float]]) -> None:
    """Each connected component becomes one box. `radial`: the box is turned about the bone's y axis to face the
    axis (snapped to 22.5 degrees), for studs and buckles on a ring. Faces buried in the parent ring band are dropped."""
    P = b.to_local(world_mc(b.obj))
    labels, n_comp = connected_components(b.obj.data)
    radial = b.s["boxes_align"] == "radial"
    b.special = []
    for c in range(n_comp):
        Q = P[labels == c]
        if len(Q) < 4:
            continue
        m = Q.mean(0)
        angle = 0.0
        if radial:
            angle = round(math.degrees(math.atan2(-m[2], m[0])) / 22.5) * 22.5
        R = axis_rot(1, angle)
        Qb = Q @ R
        lo, hi = Qb.min(0), Qb.max(0)
        faces = []
        for name in ("east", "west", "up", "down", "south", "north"):
            n = FACE_NORMAL[name]
            mid = (lo + hi) * 0.5
            half = (hi - lo) * 0.5
            outside = R @ (mid + n * (half + 0.05))  # a point just outside the face centre
            hidden = False
            if band is not None:
                rr = math.hypot(outside[0], outside[2])
                if band["r_in"] - 0.02 <= rr <= band["r_out"] + 0.02 and band["y0"] - 0.02 <= outside[1] <= band["y1"] + 0.02:
                    hidden = True
            if not hidden:
                faces.append(name)
        if faces:
            b.special.append(box_element(lo, hi, faces, 1, angle, (0.0, 0.0, 0.0), sampling="ray", ray_depth=0.03))
