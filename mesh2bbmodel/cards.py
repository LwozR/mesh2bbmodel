"""Alpha cards for thin, flat-ish parts (feathers, leaves, banners).

The bone frame is turned to the part's plane (x = span, z = plane normal facing front). Each connected component,
or a group of up to `card_group_max` small neighbouring components, becomes one flat double-sided element parallel
to that plane at its own depth, rotated in-plane about z by a multiple of 22.5 degrees. The texture is baked by rays
from the card plane onto the component's own source triangles; misses become fully transparent.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from mathutils import Matrix

from .bones import Bone
from .common import M_BL2MC, M_MC2BL, Element, box_element, connected_components, world_mc


def set_card_frame(b: Bone) -> None:
    """Turn the bone frame to the card plane. auto: PCA of the vertices; object: keep the object's own frame."""
    if b.s["card_plane"] == "object":
        return
    P = world_mc(b.obj)
    m = P.mean(0)
    _, _, vt = np.linalg.svd(P - m, full_matrices=False)
    e1, e3 = vt[0], vt[2]
    piv = np.array(b.pivot_mc)
    if ((P - piv) @ e1).mean() < 0:
        e1 = -e1
    if e3[2] > 0:  # the plane normal faces front (-z, Blockbench "north")
        e3 = -e3
    e2 = np.cross(e3, e1)
    R_mc = Matrix(np.stack([e1, e2, e3], 1).tolist())
    b.set_frame(M_MC2BL @ R_mc @ M_BL2MC)


def _angle_diff(a: float, b: float) -> float:
    d = (a - b) % 180.0
    return min(d, 180.0 - d)


def _rect(Q: np.ndarray, q: float) -> Tuple[float, float, float, float]:
    c, s = math.cos(math.radians(q)), math.sin(math.radians(q))
    x = Q[:, 0] * c + Q[:, 1] * s
    y = -Q[:, 0] * s + Q[:, 1] * c
    return float(x.min()), float(x.max()), float(y.min()), float(y.max())


def _snap_half_turn(phi: float) -> float:
    q = round(phi / 22.5) * 22.5
    while q <= -90.0:
        q += 180.0
    while q > 90.0:
        q -= 180.0
    return q


def single_card(b: Bone, tris: np.ndarray) -> None:
    """The whole bone as one double-sided card; the alpha carries the shape."""
    L = b.to_local(world_mc(b.obj))
    pad = float(b.s["card_margin_px"])
    x0, x1 = float(L[:, 0].min()) - pad, float(L[:, 0].max()) + pad
    y0, y1 = float(L[:, 1].min()) - pad, float(L[:, 1].max()) + pad
    z = float(L[:, 2].mean())
    b.cards = {0: np.arange(len(tris))}
    b.special = [Element((x0, y0, z), (x1, y1, z), ["north", "south"], sampling="card", card=0)]


def component_cards(b: Bone, tris: np.ndarray) -> None:
    """Components (or groups of small neighbouring components) -> double-sided cards."""
    s = b.s
    large_n = int(s["card_large_vertices"])
    group_max = int(s["card_group_max"])
    angle_tol = float(s["card_angle_tol"])
    depth_tol = float(s["card_depth_tol_px"])
    merge_dist = float(s["card_merge_dist_px"])
    margin = float(s["card_margin_px"])

    me = b.obj.data
    L = b.to_local(world_mc(b.obj))
    labels, n_comp = connected_components(me)
    tri_label = labels[tris[:, 0]]
    info = []
    for c in range(n_comp):
        Q = L[labels == c]
        if len(Q) < 3:
            continue
        xy = Q[:, :2] - Q[:, :2].mean(0)
        _, _, v2 = np.linalg.svd(xy, full_matrices=False)
        phi = math.degrees(math.atan2(v2[0][1], v2[0][0]))
        info.append({"c": c, "n": len(Q), "z": float(Q[:, 2].mean()), "m": Q[:, :2].mean(0), "phi": phi, "Q": Q})
    large = [i for i in info if i["n"] > large_n]
    small = sorted([i for i in info if i["n"] <= large_n], key=lambda i: (i["m"][0], i["m"][1]))

    def area(Q, q):
        x0, x1, y0, y1 = _rect(Q, q)
        return (x1 - x0 + 0.3) * (y1 - y0 + 0.3)

    groups = [[i] for i in large]
    used = set()
    for idx, item in enumerate(small):
        if idx in used:
            continue
        group = [item]
        used.add(idx)
        while len(group) < group_max:
            q = _snap_half_turn(group[0]["phi"])
            mz = np.mean([g["z"] for g in group])
            mm = np.mean([g["m"] for g in group], axis=0)
            best = None
            for j, e in enumerate(small):
                if j in used:
                    continue
                if _angle_diff(e["phi"], group[0]["phi"]) > angle_tol or abs(e["z"] - mz) > depth_tol:
                    continue
                d = float(np.linalg.norm(e["m"] - mm))
                if d > merge_dist:
                    continue
                Qb = np.concatenate([g["Q"] for g in group] + [e["Q"]], 0)
                if area(Qb, q) > 1.7 * (sum(area(g["Q"], q) for g in group) + area(e["Q"], q)):
                    continue
                if best is None or d < best[0]:
                    best = (d, j, e)
            if best is None:
                break
            group.append(best[2])
            used.add(best[1])
        groups.append(group)

    cards = []
    for group in groups:
        Qb = np.concatenate([g["Q"] for g in group], 0)
        # weighted double-angle mean (orientation without direction)
        w = np.array([g["n"] for g in group], float)
        ang = np.radians([g["phi"] for g in group]) * 2.0
        phi = math.degrees(math.atan2((w * np.sin(ang)).sum(), (w * np.cos(ang)).sum()) / 2.0)
        q = _snap_half_turn(phi)
        x0, x1, y0, y1 = _rect(Qb, q)
        x0, x1, y0, y1 = x0 - margin, x1 + margin, y0 - margin, y1 + margin
        z = float(Qb[:, 2].mean())
        backdrop = any(g["n"] > large_n for g in group)  # large parts see the whole bone (no dark gaps)
        cards.append({"q": q, "r": (x0, x1, y0, y1), "z": z, "members": [g["c"] for g in group],
                      "size": max(x1 - x0, y1 - y0), "backdrop": backdrop})

    # overlapping cards keep at least 0.06 px depth between them (no z-fighting)
    order = sorted(range(len(cards)), key=lambda i: cards[i]["z"])
    placed = []
    for i in order:
        kt = cards[i]
        c, s_ = math.cos(math.radians(kt["q"])), math.sin(math.radians(kt["q"]))
        cx = (kt["r"][0] + kt["r"][1]) * 0.5
        cy = (kt["r"][2] + kt["r"][3]) * 0.5
        kt["centre"] = np.array([cx * c - cy * s_, cx * s_ + cy * c])
        for j in placed:
            kj = cards[j]
            if np.linalg.norm(kt["centre"] - kj["centre"]) < 0.5 * (kt["size"] + kj["size"]) and kt["z"] - kj["z"] < 0.06:
                kt["z"] = kj["z"] + 0.06
        placed.append(i)

    b.special = []
    b.cards = {}
    for i, kt in enumerate(cards):
        x0, x1, y0, y1 = kt["r"]
        A = (x1 - x0) * 0.5
        B = (y1 - y0) * 0.5
        mx, my = kt["centre"]
        o = np.array([mx, my, kt["z"]])
        lo = (mx - A, my - B, kt["z"])
        hi = (mx + A, my + B, kt["z"])
        b.cards[i] = np.arange(len(tri_label)) if kt["backdrop"] else np.nonzero(np.isin(tri_label, kt["members"]))[0]
        b.special.append(box_element(lo, hi, ["north", "south"], 2, kt["q"], o, sampling="card", card=i))
