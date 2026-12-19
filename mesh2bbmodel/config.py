"""Configuration: global settings plus per-object settings.

Per-object settings are resolved in this order (later wins):
  1. `defaults` in the config file (and the built-in defaults below),
  2. glob patterns in `objects` (in file order), then the exact object name,
  3. custom properties on the Blender object, named `m2b_<key>` (e.g. `m2b_mode = "card"`),
     unless the config entry sets `"override_properties": true`.

Custom properties sit on the object itself, so they are the most specific source; the config file is the
place for defaults and for scenes you cannot (or do not want to) edit.
"""

from __future__ import annotations

import copy
import fnmatch
import json
import re
from typing import Any, Dict, Optional

from .common import log

PROP_PREFIX = "m2b_"
MODES = ("voxel", "card", "ring", "boxes", "skip")

DEFAULT_GLOBAL: Dict[str, Any] = {
    "model_name": "",  # empty: output file name
    "triangle_budget": 20000,  # 2 x textured faces
    "max_atlas_size": 2048,
    "max_textures": 2,
    "max_bones": 64,
    "bake_samples": 12,
    "global_grid_px": 1.0,  # shared culling grid for `static` voxel bones
    "ground_cull": False,  # drop static voxels below y = 0 and down faces resting on it
    "emissive_suffix": "_glow",  # bones whose name ends with this bake flat colour (no AO)
    "slant_attribute": "m2b_slant",  # integer FACE attribute marking slanted slabs in voxel objects
    "bone_extent_warn_px": 48.0,
    "uniform_atlas_size": True,  # give every atlas the size of the largest one
    "convert_unlisted": True,  # convert mesh objects that no config entry or property mentions
    "write_png": True,  # also write the atlases next to the .bbmodel
    "defaults": {},
    "objects": {},
}

DEFAULT_OBJECT: Dict[str, Any] = {
    "mode": "voxel",
    "bone": "",  # empty: sanitised object name
    "parent": "",  # empty: the Blender parent's bone, if it is converted
    "texture": "main",  # atlas name; at most `max_textures` distinct names
    "voxel_px": 1.0,
    "texel_density": 32,  # texture px per block (16 = one texel per Minecraft pixel)
    "static": False,  # never animated: may share the global culling grid
    "emissive": False,
    "bake_ao": True,
    "bake_samples": 0,  # 0: global bake_samples
    "bake_target": "auto",  # auto | vertex | image
    "cavity": 0.0,  # strength 0..1, or a list of [blur_iterations, strength] pairs
    "sharpen": 0.0,  # local contrast on baked vertex colours (vertex bake only)
    "despeckle": False,  # remove single voxels with no face neighbour
    "shadow_floor": 0.38,  # texels never darker than this x the bone's median colour
    "coarsen": True,  # the budget loop may enlarge voxel_px
    "coarsen_priority": 0,  # lower is coarsened first
    "max_triangles": 0,  # per-bone budget, 0 = none
    "ring_segments": 32,  # 16, or 32 (adds a virtual `<bone>_offset` child bone)
    "boxes_align": "radial",  # radial (snap about the bone's y axis) | local
    "card_layout": "components",  # components | single
    "card_plane": "auto",  # auto (PCA plane) | object (object's local XY plane faces front)
    "card_group_max": 3,
    "card_angle_tol": 14.0,
    "card_depth_tol_px": 0.3,
    "card_merge_dist_px": 3.2,
    "card_large_vertices": 100,
    "card_margin_px": 0.12,
    "card_ray_depth_px": 3.2,
    "card_shadow_floor": 0.62,
    "override_properties": False,
}

_NUMERIC_POSITIVE = ("voxel_px", "texel_density")


def sanitize_bone_name(name: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", name.strip().lower()).strip("_")
    return s or "bone"


def load_config(path: Optional[str]) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_GLOBAL)
    if path:
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        for key, value in user.items():
            if key.startswith("_"):
                continue  # comments
            if key not in DEFAULT_GLOBAL:
                log(f"warning: unknown config key '{key}' ignored")
                continue
            cfg[key] = value
    for key in cfg["defaults"]:
        if key not in DEFAULT_OBJECT:
            log(f"warning: unknown object setting '{key}' in defaults")
    for pattern, entry in cfg["objects"].items():
        for key in entry:
            if key not in DEFAULT_OBJECT and not key.startswith("_"):
                log(f"warning: unknown object setting '{key}' for '{pattern}'")
    return cfg


def _matching_entries(cfg: Dict[str, Any], name: str):
    exact = None
    for pattern, entry in cfg["objects"].items():
        if pattern == name:
            exact = entry
        elif any(ch in pattern for ch in "*?[") and fnmatch.fnmatchcase(name, pattern):
            yield entry
    if exact is not None:
        yield exact


def object_properties(obj) -> Dict[str, Any]:
    out = {}
    for key in obj.keys():
        if key.startswith(PROP_PREFIX):
            k = key[len(PROP_PREFIX):]
            if k in DEFAULT_OBJECT:
                v = obj[key]
                if hasattr(v, "to_list"):
                    v = v.to_list()
                elif hasattr(v, "to_dict"):
                    v = v.to_dict()
                out[k] = v
    return out


def object_settings(cfg: Dict[str, Any], obj) -> Optional[Dict[str, Any]]:
    """Resolved settings for one object, or None if the object is not converted."""
    s = copy.deepcopy(DEFAULT_OBJECT)
    s.update({k: v for k, v in cfg["defaults"].items() if k in DEFAULT_OBJECT})
    entries = list(_matching_entries(cfg, obj.name))
    props = object_properties(obj)
    if not entries and not props and not cfg["convert_unlisted"]:
        return None
    if not entries and not props and obj.hide_render:
        return None
    file_values: Dict[str, Any] = {}
    for e in entries:
        file_values.update({k: v for k, v in e.items() if k in DEFAULT_OBJECT})
    if file_values.get("override_properties"):
        s.update(props)
        s.update(file_values)
    else:
        s.update(file_values)
        s.update(props)
    s["mode"] = str(s["mode"]).lower()
    if s["mode"] not in MODES:
        raise ValueError(f"object '{obj.name}': unknown mode '{s['mode']}' (expected one of {', '.join(MODES)})")
    if s["mode"] == "skip":
        return None
    for key in _NUMERIC_POSITIVE:
        if float(s[key]) <= 0:
            raise ValueError(f"object '{obj.name}': {key} must be > 0")
    if int(s["ring_segments"]) not in (16, 32):
        raise ValueError(f"object '{obj.name}': ring_segments must be 16 or 32")
    s["bone"] = sanitize_bone_name(s["bone"] or obj.name)
    s["parent"] = sanitize_bone_name(s["parent"]) if s["parent"] else ""
    return s


def cavity_scales(value) -> list:
    """Normalise the `cavity` setting to [(blur_iterations, strength), ...]."""
    if value in (None, 0, 0.0, False):
        return []
    if isinstance(value, (int, float)):
        return [(3, float(value))]
    return [(int(b), float(g)) for b, g in value]
