"""Blockbench 4.10 "free" model JSON (box_uv false), as read by Blockbench and ModelEngine R4."""

from __future__ import annotations

import base64
import math
import uuid
from typing import Dict, List

import numpy as np

from .common import FACE_NAMES


def _r(values) -> List[float]:
    return [round(float(x), 4) for x in values]


def element_json(bone, e, index: int, uv_of: Dict) -> dict:
    off = np.zeros(3) if bone.global_grid else np.array(bone.o_g)
    faces = {f: {"uv": [0, 0, 0, 0], "texture": None} for f in FACE_NAMES}
    for f in e.faces:
        x0, y0, x1, y1, tex = uv_of[(id(e), f)]
        faces[f] = {"uv": [x0, y0, x1, y1], "texture": tex}
    tex_index = next((faces[f]["texture"] for f in e.faces), 0)
    js = {
        "name": f"{bone.name}_{index}", "box_uv": False, "rescale": False, "locked": False,
        "render_order": "default", "allow_mirror_modeling": True,
        "from": _r(e.lo + off), "to": _r(e.hi + off),
        "autouv": 0, "color": int(tex_index) % 8,
        "origin": _r(e.origin + off if e.rot is not None else np.array(bone.o_g)),
        "faces": faces, "type": "cube", "uuid": str(uuid.uuid4()),
    }
    if e.rot is not None:
        rot = [0.0, 0.0, 0.0]
        rot[e.rot[0]] = float(e.rot[1])
        js["rotation"] = rot
    return js


def texture_json(index: int, name: str, size: int, png: bytes) -> dict:
    return {
        "path": "", "name": name, "folder": "block", "namespace": "", "id": str(index),
        "width": size, "height": size, "uv_width": size, "uv_height": size, "particle": False,
        "use_as_default": False, "layers_enabled": False, "sync_to_project": "", "render_mode": "default",
        "render_sides": "auto", "frame_time": 1, "frame_order_type": "loop", "frame_order": "",
        "frame_interpolate": False, "visible": True, "internal": True, "saved": False,
        "uuid": str(uuid.uuid4()), "source": "data:image/png;base64," + base64.b64encode(png).decode(),
    }


def outliner(bones, model_name: str) -> dict:
    by_name = {b.name: b for b in bones}
    children: Dict[str, list] = {}
    for b in bones:
        parent = b.parent if b.parent in by_name else ""
        children.setdefault(parent, []).append(b)

    def group(b, colour: int) -> dict:
        eu = b.r_g.to_euler("XYZ")
        rot = [round(math.degrees(eu.x), 4), round(math.degrees(eu.y), 4), round(math.degrees(eu.z), 4)]
        g = {"name": b.name, "origin": _r(b.o_g), "color": colour % 8,
             "uuid": str(uuid.uuid4()), "export": True, "mirror_uv": False, "isOpen": True, "locked": False,
             "visibility": True, "autouv": 0, "children": [e["uuid"] for e in b.json_elements]}
        if any(abs(r) > 1e-4 for r in rot):
            g["rotation"] = rot
        for c in sorted(children.get(b.name, []), key=lambda x: x.name):
            g["children"].append(group(c, colour + 1))
        return g

    return {"name": model_name, "origin": [0.0, 0.0, 0.0], "color": 0, "uuid": str(uuid.uuid4()), "export": True,
            "mirror_uv": False, "isOpen": True, "locked": False, "visibility": True, "autouv": 0,
            "children": [group(b, i) for i, b in enumerate(sorted(children.get("", []), key=lambda x: x.name))]}


def model_json(model_name: str, elements: List[dict], root: dict, textures: List[dict], resolution: int) -> dict:
    return {
        "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
        "name": model_name, "model_identifier": "", "visible_box": [1, 1, 0], "variable_placeholders": "",
        "variable_placeholder_buttons": [], "timeline_setups": [], "unhandled_root_fields": {},
        "resolution": {"width": resolution, "height": resolution},
        "elements": elements,
        "outliner": [root],
        "textures": textures,
        "animations": [],
    }


def element_corners(e: dict) -> List[np.ndarray]:
    lo, hi = np.array(e["from"], float), np.array(e["to"], float)
    pts = [np.array([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    rot = e.get("rotation")
    if rot and any(abs(r) > 1e-9 for r in rot):
        from .common import axis_rot
        axis = int(np.argmax(np.abs(rot)))
        R = axis_rot(axis, rot[axis])
        o = np.array(e["origin"], float)
        pts = [o + R @ (p - o) for p in pts]
    return pts
