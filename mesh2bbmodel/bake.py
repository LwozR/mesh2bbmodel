"""Bake colour from the high-poly source and sample it per texel.

Cycles DIFFUSE bake under a uniform white sky with lamps hidden and metalness zeroed: the result is base colour x
sky visibility (soft ambient occlusion, no directional light). Emissive bones and bones with `bake_ao: false` get
the colour pass only. An optional cavity map (mesh concavity, blurred) darkens creases further.

Dense meshes bake to vertex colours; coarse ones get a temporary smart-UV image. Each atlas texel then finds the
source surface with a BVH: first a ray from outside along the face normal (so nested parts and deep carving pick the
visible outer surface), falling back to the nearest point.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .common import PX_PER_BLOCK, log
from .config import cavity_scales

BAKE_NODE = "_m2b_bake_target"


def _world_with_background(name: str, colour=(1.0, 1.0, 1.0, 1.0), strength: float = 1.0):
    w = bpy.data.worlds.get(name) or bpy.data.worlds.new(name)
    if w.node_tree is None:  # Blender < 5: node trees are opt-in
        w.use_nodes = True
    nt = w.node_tree
    bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None)
    if bg is None:
        bg = nt.nodes.new("ShaderNodeBackground")
        out = next((n for n in nt.nodes if n.type == "OUTPUT_WORLD"), None) or nt.nodes.new("ShaderNodeOutputWorld")
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    bg.inputs["Color"].default_value = colour
    bg.inputs["Strength"].default_value = strength
    return w


class BakeEnvironment:
    """Temporarily set the scene up for baking; everything is restored on exit."""

    def __init__(self, scn, hide_objects: List):
        self.scn = scn
        self.hide_objects = hide_objects
        self._restore = []
        self.temp_materials: List = []
        self.touched_materials: set = set()

    def __enter__(self):
        scn = self.scn
        self._engine = scn.render.engine
        self._world = scn.world
        scn.render.engine = "CYCLES"
        self._cycles = (scn.cycles.device, scn.cycles.use_denoising, scn.cycles.samples)
        scn.cycles.device = "CPU"
        scn.cycles.use_denoising = False
        scn.render.bake.use_selected_to_active = False
        scn.world = _world_with_background("_m2b_white_sky")
        for mat in bpy.data.materials:
            if mat.node_tree is None:
                continue
            for nd in mat.node_tree.nodes:
                if nd.type == "BSDF_PRINCIPLED" and not nd.inputs["Metallic"].is_linked:
                    self._restore.append((nd.inputs["Metallic"], "default_value", nd.inputs["Metallic"].default_value))
                    nd.inputs["Metallic"].default_value = 0.0
        for o in scn.objects:
            if o.type == "LIGHT" and not o.hide_render:
                self._restore.append((o, "hide_render", False))
                o.hide_render = True
        for o in self.hide_objects:
            if not o.hide_render:
                self._restore.append((o, "hide_render", False))
                o.hide_render = True
        return self

    def __exit__(self, *exc):
        scn = self.scn
        for target, attr, value in reversed(self._restore):
            try:
                setattr(target, attr, value)
            except ReferenceError:
                pass
        scn.world = self._world
        scn.cycles.device, scn.cycles.use_denoising, scn.cycles.samples = self._cycles
        scn.render.engine = self._engine
        for mat in list(self.touched_materials):
            try:
                nd = mat.node_tree.nodes.get(BAKE_NODE)
                if nd is not None:
                    mat.node_tree.nodes.remove(nd)
            except ReferenceError:
                pass
        for mat in self.temp_materials:
            bpy.data.materials.remove(mat)
        w = bpy.data.worlds.get("_m2b_white_sky")
        if w is not None and w.users == 0:
            bpy.data.worlds.remove(w)
        return False


def _vertex_adjacency(me) -> np.ndarray:
    ed = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ed)
    return ed.reshape(-1, 2)


def _smooth(values: np.ndarray, edges: np.ndarray, iterations: int) -> np.ndarray:
    deg = np.bincount(edges.ravel(), minlength=len(values)).astype(np.float64)
    v = values.copy()
    for _ in range(iterations):
        t = np.zeros_like(v)
        np.add.at(t, edges[:, 0], v[edges[:, 1]])
        np.add.at(t, edges[:, 1], v[edges[:, 0]])
        shape = (-1,) + (1,) * (v.ndim - 1)
        v = (v + t) / (1.0 + deg).reshape(shape)
    return v


def cavity_map(cw: np.ndarray, normals: np.ndarray, edges: np.ndarray, blur: int) -> np.ndarray:
    """Per-vertex concavity, 0 (flat or convex) .. 1 (deepest crease), blurred and normalised."""
    if len(edges) == 0:
        return np.zeros(len(cw))
    d = cw[edges[:, 1]] - cw[edges[:, 0]]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    s = np.zeros(len(cw))
    np.add.at(s, edges[:, 0], (normals[edges[:, 0]] * d).sum(1))
    np.add.at(s, edges[:, 1], -(normals[edges[:, 1]] * d).sum(1))
    deg = np.maximum(np.bincount(edges.ravel(), minlength=len(cw)), 1)
    dirt = np.clip(s / deg, 0.0, None)  # neighbours above the tangent plane: concave
    dirt = _smooth(dirt, edges, blur)
    pos = dirt[dirt > 1e-9]
    if len(pos) == 0:
        return np.zeros(len(cw))
    return np.clip(dirt / max(float(np.percentile(pos, 95)), 1e-9), 0.0, 1.0)


class BakeSource:
    """One bone's high-poly surface (Blender world space) with its baked colour."""

    def __init__(self, bone, scn, env: BakeEnvironment, default_samples: int):
        self.bone = bone
        obj = bone.obj
        me = obj.data
        me.calc_loop_triangles()
        n_v = len(me.vertices)
        co = np.empty(n_v * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        W = np.array(obj.matrix_world)
        self.cw = co @ W[:3, :3].T + W[:3, 3]
        nr = np.empty(n_v * 3, dtype=np.float64)
        me.vertices.foreach_get("normal", nr)
        nr = nr.reshape(-1, 3) @ np.linalg.inv(W[:3, :3])
        self.nw = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-12)
        lt = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", lt)
        self.tri = lt.reshape(-1, 3)
        ll = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("loops", ll)
        self.tri_loop = ll.reshape(-1, 3)
        self.bvh = BVHTree.FromPolygons([tuple(v) for v in self.cw], [tuple(t) for t in self.tri], all_triangles=True)
        self.sub_bvh: Dict = {}
        self.mode = "vertex"
        self.colour_v: Optional[np.ndarray] = None
        self.factor_v: Optional[np.ndarray] = None
        self.img: Optional[np.ndarray] = None
        self.uv: Optional[np.ndarray] = None
        self._bake(scn, env, default_samples)

    # ---------------------------------------------------------------- bake
    def _choose_target(self) -> str:
        t = self.bone.s["bake_target"]
        if t in ("vertex", "image"):
            return t
        # vertex colours only when (nearly) all of the surface is denser than the texels it will feed:
        # a dense part must not hide a few large coarse faces (they would get one colour per corner)
        t = self.tri
        if len(t) == 0:
            return "image"
        a, b, c = self.cw[t[:, 0]], self.cw[t[:, 1]], self.cw[t[:, 2]]
        longest = np.maximum(np.maximum(np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1)), np.linalg.norm(a - c, axis=1))
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        coarse = longest * self.bone.density * PX_PER_BLOCK > 2.0
        return "image" if area[coarse].sum() > 0.05 * max(area.sum(), 1e-12) else "vertex"

    def _bake(self, scn, env: BakeEnvironment, default_samples: int) -> None:
        b = self.bone
        obj = b.obj
        me = obj.data
        for o in bpy.context.view_layer.objects:
            o.select_set(False)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        colour_only = b.emissive or not b.s["bake_ao"]
        passes = {"COLOR"} if colour_only else {"DIRECT", "INDIRECT", "COLOR"}
        samples = int(b.s["bake_samples"]) or int(default_samples)
        scn.cycles.samples = 1 if colour_only else max(1, samples)
        if not any(slot.material for slot in obj.material_slots):
            mat = bpy.data.materials.new("_m2b_default")
            env.temp_materials.append(mat)
            obj.data.materials.append(mat)
        target = self._choose_target()
        if target == "vertex":
            ca = me.color_attributes.get("m2b_bake") or me.color_attributes.new("m2b_bake", "FLOAT_COLOR", "POINT")
            me.color_attributes.active_color = ca
            bpy.ops.object.bake(type="DIFFUSE", pass_filter=passes, target="VERTEX_COLORS", use_clear=True, margin=0)
            arr = np.empty(len(me.vertices) * 4, dtype=np.float32)
            ca.data.foreach_get("color", arr)
            self.colour_v = arr.reshape(-1, 4)[:, :3].astype(np.float64)
            self.mode = "vertex"
        else:
            me.uv_layers.new(name="m2b_bake_uv")
            me.uv_layers.active = me.uv_layers["m2b_bake_uv"]
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project(angle_limit=math.radians(60.0), island_margin=0.004, area_weight=0.0, scale_to_bounds=False)
            bpy.ops.object.mode_set(mode="OBJECT")
            t = self.tri
            area = 0.5 * np.linalg.norm(np.cross(self.cw[t[:, 1]] - self.cw[t[:, 0]], self.cw[t[:, 2]] - self.cw[t[:, 0]]), axis=1).sum()
            want = math.sqrt(max(area, 1e-6)) * b.density * PX_PER_BLOCK * 2.2
            size = int(2 ** math.ceil(math.log2(max(256.0, min(2048.0, want)))))
            img = bpy.data.images.new(f"_m2b_bake_{obj.name}", size, size, alpha=False, float_buffer=True)
            for slot in obj.material_slots:
                mat = slot.material
                if mat is None:
                    continue
                if mat.node_tree is None:  # Blender < 5: node trees are opt-in
                    mat.use_nodes = True
                nt = mat.node_tree
                nd = nt.nodes.get(BAKE_NODE) or nt.nodes.new("ShaderNodeTexImage")
                nd.name = BAKE_NODE
                nd.image = img
                nt.nodes.active = nd
                env.touched_materials.add(mat)
            bpy.ops.object.bake(type="DIFFUSE", pass_filter=passes, target="IMAGE_TEXTURES", use_clear=True, margin=6)
            px = np.empty(size * size * 4, dtype=np.float32)
            img.pixels.foreach_get(px)
            self.img = px.reshape(size, size, 4)[:, :, :3].astype(np.float64)
            uv = np.empty(len(me.loops) * 2, dtype=np.float64)
            me.uv_layers["m2b_bake_uv"].data.foreach_get("uv", uv)  # re-fetch: edit mode rebuilt the layers
            uv = uv.reshape(-1, 2)
            bad = ~np.isfinite(uv).all(1)
            if bad.any():  # degenerate faces can get NaN UVs: they fall back to the image centre
                log(f"  {b.name}: {int(bad.sum())} loops without valid bake UVs")
                uv[bad] = 0.5
            self.uv = uv
            self.mode = "image"
            bpy.data.images.remove(img)

        scales = [] if colour_only else cavity_scales(b.s["cavity"])
        if scales:
            edges = _vertex_adjacency(me)
            f = np.ones(len(self.cw))
            for blur, strength in scales:
                cav = cavity_map(self.cw, self.nw, edges, blur)
                f *= 1.0 - strength * cav
                log(f"  {b.name}: cavity (blur {blur}, strength {strength}) mean x{(1.0 - strength * cav).mean():.3f}")
            self.factor_v = f
        sharpen = float(b.s["sharpen"])
        if sharpen > 0 and self.mode == "vertex":
            edges = _vertex_adjacency(me)
            c = self.colour_v * (self.factor_v[:, None] if self.factor_v is not None else 1.0)
            blurred = _smooth(c, edges, 3)
            self.colour_v = np.clip(c + sharpen * (c - blurred), 0.0, 1.0)
            self.factor_v = None
        elif sharpen > 0:
            log(f"  {b.name}: 'sharpen' needs a vertex bake; skipped (image bake)")
        log(f"  {b.name}: baked to {self.mode}{'' if colour_only else f', {scn.cycles.samples} samples'}")

    # ------------------------------------------------------------ sampling
    def _colour_at(self, loc: np.ndarray, idx: np.ndarray) -> np.ndarray:
        t = self.tri[idx]
        a = self.cw[t[:, 0]]
        b = self.cw[t[:, 1]]
        c = self.cw[t[:, 2]]
        v0 = b - a
        v1 = c - a
        v2 = loc - a
        d00 = (v0 * v0).sum(1)
        d01 = (v0 * v1).sum(1)
        d11 = (v1 * v1).sum(1)
        d20 = (v2 * v0).sum(1)
        d21 = (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01
        den = np.where(np.abs(den) < 1e-18, 1e-18, den)
        bv = (d11 * d20 - d01 * d21) / den
        bw = (d00 * d21 - d01 * d20) / den
        bu = 1.0 - bv - bw
        bar = np.clip(np.stack([bu, bv, bw], 1), 0.0, 1.0)
        bar /= np.maximum(bar.sum(1, keepdims=True), 1e-9)
        if self.mode == "vertex":
            cv = self.colour_v
            out = cv[t[:, 0]] * bar[:, 0:1] + cv[t[:, 1]] * bar[:, 1:2] + cv[t[:, 2]] * bar[:, 2:3]
        else:
            tl = self.tri_loop[idx]
            uv = self.uv[tl[:, 0]] * bar[:, 0:1] + self.uv[tl[:, 1]] * bar[:, 1:2] + self.uv[tl[:, 2]] * bar[:, 2:3]
            H, Wd = self.img.shape[:2]
            x = np.clip(uv[:, 0] * Wd - 0.5, 0, Wd - 1.001)
            y = np.clip(uv[:, 1] * H - 0.5, 0, H - 1.001)
            x0 = np.floor(x).astype(int)
            y0 = np.floor(y).astype(int)
            fx = (x - x0)[:, None]
            fy = (y - y0)[:, None]
            im = self.img
            out = (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy)
                   + im[y0 + 1, x0] * (1 - fx) * fy + im[y0 + 1, x0 + 1] * fx * fy)
        if self.factor_v is not None:
            f = self.factor_v
            out = out * (f[t[:, 0]] * bar[:, 0] + f[t[:, 1]] * bar[:, 1] + f[t[:, 2]] * bar[:, 2])[:, None]
        return out

    def colours(self, points: np.ndarray, normals: np.ndarray, depth: float) -> np.ndarray:
        """Ray from outside inwards (visible outer surface); nearest point if the ray misses."""
        n = len(points)
        idx = np.zeros(n, dtype=np.int64)
        loc = np.zeros((n, 3))
        ok = np.zeros(n, dtype=bool)
        bvh = self.bvh
        for i in range(n):
            p = Vector(points[i])
            nn = Vector(normals[i])
            r = bvh.ray_cast(p + nn * (depth * 1.2), -nn, depth * 2.6)
            if r[0] is None:
                r = bvh.find_nearest(p)
            if r[0] is not None:
                loc[i] = r[0]
                idx[i] = r[2]
                ok[i] = True
        out = self._colour_at(loc, idx)
        out[~ok] = 0.5
        return out

    def card_colours(self, key, triangles: np.ndarray, points: np.ndarray, normal: np.ndarray, depth: float) -> Tuple[np.ndarray, np.ndarray]:
        """Rays from the card plane onto that card's own triangles only: colour and coverage (alpha)."""
        if key not in self.sub_bvh:
            sub = self.tri[triangles]
            used = np.unique(sub)
            remap = {int(v): i for i, v in enumerate(used)}
            sub2 = [tuple(remap[int(v)] for v in t) for t in sub]
            self.sub_bvh[key] = (BVHTree.FromPolygons([tuple(self.cw[v]) for v in used], sub2, all_triangles=True), triangles)
        bvh, tris = self.sub_bvh[key]
        n = len(points)
        idx = np.zeros(n, dtype=np.int64)
        loc = np.zeros((n, 3))
        ok = np.zeros(n, dtype=bool)
        nn = Vector(normal)
        for i in range(n):
            p = Vector(points[i])
            r = bvh.ray_cast(p + nn * depth, -nn, depth * 2.0)
            if r[0] is not None:
                loc[i] = r[0]
                idx[i] = tris[r[2]]
                ok[i] = True
        out = np.zeros((n, 3))
        if ok.any():
            out[ok] = self._colour_at(loc[ok], idx[ok])
            out[~ok] = np.median(out[ok], axis=0)
        return out, ok
