"""Texture atlases: every textured face gets its own rectangle (shelf packing, smallest power-of-two square)."""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import bpy
import numpy as np

from .common import face_size, log


class FaceRecord:
    __slots__ = ("bone", "element", "face", "atlas", "tw", "th", "uv")

    def __init__(self, bone, element, face, atlas, tw, th):
        self.bone = bone
        self.element = element
        self.face = face
        self.atlas = atlas
        self.tw = tw
        self.th = th
        self.uv = None  # (x0, y0, x1, y1)


def shelf_pack(items: List[Tuple[int, int, int]], max_size: int, min_size: int = 16) -> Tuple[int, Dict[int, Tuple[int, int]]]:
    """Pack (id, w, h) rectangles; returns (size, {id: (x, y)}) or (-1, {}) if nothing up to max_size fits."""
    ordered = sorted(items, key=lambda t: (-t[2], -t[1]))
    size = min_size
    while size <= max_size:
        x = y = shelf = 0
        pos: Dict[int, Tuple[int, int]] = {}
        fits = True
        for i, w, h in ordered:
            if w > size:
                fits = False
                break
            if x + w > size:
                x, y, shelf = 0, y + shelf, 0
            if y + h > size:
                fits = False
                break
            pos[i] = (x, y)
            x += w
            shelf = max(shelf, h)
        if fits:
            return size, pos
        size *= 2
    return -1, {}


class Atlas:
    def __init__(self, name: str, index: int):
        self.name = name
        self.index = index
        self.size = 0
        self.scale = 1.0
        self.pixels: np.ndarray = np.zeros((0, 0, 4), dtype=np.float32)


def face_records(bones, atlas_names: List[str]) -> List[FaceRecord]:
    records = []
    for b in bones:
        for e in b.special:
            dens = e.density or b.density
            for f in e.faces:
                a, c = face_size(e, f)
                tw = max(1, int(round(a * dens)))
                th = max(1, int(round(c * dens)))
                records.append(FaceRecord(b, e, f, atlas_names.index(b.texture), tw, th))
    return records


def layout_atlases(records: List[FaceRecord], atlas_names: List[str], max_size: int, uniform: bool) -> List[Atlas]:
    atlases = []
    for ai, name in enumerate(atlas_names):
        atlas = Atlas(name, ai)
        mine = [r for r in records if r.atlas == ai]
        if not mine:
            continue
        size, pos = shelf_pack([(n, r.tw, r.th) for n, r in enumerate(mine)], max_size)
        while size < 0:
            atlas.scale *= 0.5
            log(f"atlas '{name}' does not fit {max_size}px: texel density x{atlas.scale}")
            for r in mine:
                r.tw = max(1, r.tw // 2)
                r.th = max(1, r.th // 2)
            size, pos = shelf_pack([(n, r.tw, r.th) for n, r in enumerate(mine)], max_size)
        for n, r in enumerate(mine):
            x, y = pos[n]
            r.uv = (x, y, x + r.tw, y + r.th)
        atlas.size = size
        used = sum(r.tw * r.th for r in mine)
        log(f"atlas '{name}': {size}x{size}, {len(mine)} faces, {100.0 * used / (size * size):.0f}% used")
        atlases.append(atlas)
    if uniform and atlases:
        common = max(a.size for a in atlases)
        for a in atlases:
            a.size = common
    for a in atlases:
        a.pixels = np.zeros((a.size, a.size, 4), dtype=np.float32)
    return atlases


def save_png(atlas: Atlas, path: str) -> bytes:
    """Write the atlas as an 8-bit RGBA PNG through Blender and return the file bytes."""
    im = bpy.data.images.new(f"_m2b_atlas_{atlas.index}", atlas.size, atlas.size, alpha=True)
    try:
        im.colorspace_settings.name = "sRGB"
        im.alpha_mode = "STRAIGHT"
        im.pixels.foreach_set(np.flipud(atlas.pixels).ravel().astype(np.float32))
        im.filepath_raw = path
        im.file_format = "PNG"
        im.save()
    finally:
        bpy.data.images.remove(im)
    with open(path, "rb") as f:
        return f.read()


def atlas_png_bytes(atlas: Atlas, out_dir: str, base: str, keep: bool) -> Tuple[str, bytes]:
    name = f"{base}_{atlas.name}.png"
    path = os.path.join(out_dir, name)
    data = save_png(atlas, path)
    if not keep:
        os.remove(path)
    return name, data
