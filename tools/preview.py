"""Render a .bbmodel in Blender the way Minecraft shades it, optionally next to the source scene.

    # model only
    blender -b --factory-startup -P tools/preview.py -- --bbmodel model.bbmodel --out previews/
    # source (lit) | Minecraft side by side, from the same cameras
    blender -b scene.blend -P tools/preview.py -- --bbmodel model.bbmodel --out previews/ --source

The model is rebuilt face by face from the JSON (element and group rotations, UVs, null faces skipped) with
nearest-neighbour texture filtering, alpha cut-out at 0.1, back-face culling and Minecraft's fixed face shading
(up 1.0, north/south 0.8, east/west 0.6, down 0.5; slanted faces interpolated). Bones whose name ends with
--emissive-suffix are drawn unshaded.

Options: --views front,three_quarter,side,back  --focus BONE[,BONE...] (frame only these bones)
         --size 900  --prefix NAME  --emissive-suffix _glow  --samples 16
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import struct
import tempfile
import zlib

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

UV_AXES = {
    "north": (0, -1, 1, -1), "south": (0, 1, 1, -1), "west": (2, 1, 1, -1),
    "east": (2, -1, 1, -1), "up": (0, 1, 2, 1), "down": (0, 1, 2, -1),
}
FACE_AXIS = {"east": (0, 1), "west": (0, -1), "up": (1, 1), "down": (1, -1), "south": (2, 1), "north": (2, -1)}
VIEWS = {  # camera direction from the target (Blender axes; the model's front faces -Y)
    "front": Vector((0.0, -1.0, 0.18)),
    "three_quarter": Vector((-0.8, -1.0, 0.5)),
    "side": Vector((-1.0, 0.0, 0.18)),
    "back": Vector((0.3, 1.0, 0.3)),
    "top": Vector((0.25, -0.5, 1.0)),
}


def mc2bl(p) -> Vector:
    return Vector((-p[0] / 16.0, p[2] / 16.0, p[1] / 16.0))


def set_eevee(scn) -> None:
    for name in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            scn.render.engine = name
            return
        except TypeError:
            continue


def node_tree(m):
    if m.node_tree is None:
        m.use_nodes = True
    return m.node_tree


def world(name, colour, strength):
    w = bpy.data.worlds.new(name)
    if w.node_tree is None:
        w.use_nodes = True
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = colour
    bg.inputs["Strength"].default_value = strength
    return w


def build_minecraft_scene(path: str, emissive_suffix: str):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    scn = bpy.data.scenes.new("m2b_preview")
    imgs = {}
    for t in d["textures"]:
        data = base64.b64decode(t["source"].split(",", 1)[1])
        tmp = os.path.join(tempfile.gettempdir(), f"_m2b_preview_{os.getpid()}_{t['id']}.png")
        with open(tmp, "wb") as fh:
            fh.write(data)
        im = bpy.data.images.load(tmp)
        im.pack()
        os.remove(tmp)
        imgs[int(t["id"])] = (im, t.get("uv_width", t["width"]), t.get("uv_height", t["height"]))
    mats = {}
    for slot, (im, _, _) in imgs.items():
        m = bpy.data.materials.new(f"m2b_preview_{slot}")
        nt = node_tree(m)
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        tx = nt.nodes.new("ShaderNodeTexImage")
        tx.image = im
        tx.interpolation = "Closest"
        at = nt.nodes.new("ShaderNodeAttribute")
        at.attribute_name = "mc_shade"
        mul = nt.nodes.new("ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        em = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(tx.outputs["Color"], mul.inputs["A"])
        nt.links.new(at.outputs["Color"], mul.inputs["B"])
        nt.links.new(mul.outputs["Result"], em.inputs["Color"])
        cut = nt.nodes.new("ShaderNodeMath")
        cut.operation = "GREATER_THAN"
        cut.inputs[1].default_value = 0.1
        nt.links.new(tx.outputs["Alpha"], cut.inputs[0])
        clear = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(cut.outputs["Value"], mix.inputs["Fac"])
        nt.links.new(clear.outputs["BSDF"], mix.inputs[1])
        nt.links.new(em.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        m.use_backface_culling = True
        try:
            m.surface_render_method = "DITHERED"
        except Exception:
            pass
        mats[slot] = m

    by_uuid = {e["uuid"]: e for e in d["elements"]}
    verts, faces, uvs, cols, mids, owner = [], [], [], [], [], []
    slots = list(mats.keys())

    def walk(g, A_p: Matrix, b_p: Vector):
        o = Vector(g["origin"])
        R = Euler([math.radians(a) for a in g.get("rotation", [0, 0, 0])], "XYZ").to_matrix()
        A = A_p @ R
        b = A_p @ (o - R @ o) + b_p
        glow = bool(emissive_suffix) and g["name"].endswith(emissive_suffix)
        for c in g["children"]:
            if not isinstance(c, str):
                walk(c, A, b)
                continue
            e = by_uuid.get(c)
            if e is None:
                continue
            lo, hi = e["from"], e["to"]
            er = e.get("rotation")
            if er and any(abs(x) > 1e-9 for x in er):
                Re = Euler([math.radians(x) for x in er], "XYZ").to_matrix()
                eo = Vector(e["origin"])
            else:
                Re = eo = None
            for fname, fv in e["faces"].items():
                if fv.get("texture") is None:
                    continue
                slot = int(fv["texture"])
                _, uw, uh = imgs[slot]
                axis, sign = FACE_AXIS[fname]
                ua, us, va, vs = UV_AXES[fname]
                u1, v1, u2, v2 = fv["uv"]
                corners, cuv = [], []
                for (a_, b_) in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = [0.0, 0.0, 0.0]
                    p[axis] = hi[axis] if sign > 0 else lo[axis]
                    p[ua] = lo[ua] + (hi[ua] - lo[ua]) * a_ if us > 0 else hi[ua] - (hi[ua] - lo[ua]) * a_
                    p[va] = lo[va] + (hi[va] - lo[va]) * b_ if vs > 0 else hi[va] - (hi[va] - lo[va]) * b_
                    pv = Vector(p)
                    if Re is not None:
                        pv = eo + Re @ (pv - eo)
                    corners.append(mc2bl(A @ pv + b))
                    cuv.append(((u1 + (u2 - u1) * a_) / uw, 1.0 - (v1 + (v2 - v1) * b_) / uh))
                n = Vector((0.0, 0.0, 0.0))
                n[axis] = float(sign)
                if Re is not None:
                    n = Re @ n
                nw = (A @ n).normalized()
                # Minecraft face shading, interpolated for slanted faces: x^2 0.6 + y^2 (3 + y) / 4 + z^2 0.8
                shade = 1.0 if glow else min(1.0, nw.x * nw.x * 0.6 + nw.y * nw.y * (3.0 + nw.y) / 4.0 + nw.z * nw.z * 0.8)
                nb = mc2bl(nw * 16.0)
                if (corners[1] - corners[0]).cross(corners[2] - corners[0]).dot(nb) < 0:  # outward winding
                    corners = [corners[0], corners[3], corners[2], corners[1]]
                    cuv = [cuv[0], cuv[3], cuv[2], cuv[1]]
                i0 = len(verts)
                verts.extend(corners)
                faces.append((i0, i0 + 1, i0 + 2, i0 + 3))
                uvs.extend(cuv)
                cols.extend([(shade, shade, shade, 1.0)] * 4)
                mids.append(slots.index(slot))
                owner.append(g["name"])

    for g in d["outliner"]:
        walk(g, Matrix.Identity(3), Vector((0, 0, 0)))

    me = bpy.data.meshes.new("m2b_preview")
    me.from_pydata([tuple(v) for v in verts], [], faces)
    for s in slots:
        me.materials.append(mats[s])
    me.polygons.foreach_set("material_index", mids)
    uvl = me.uv_layers.new(name="UV")
    uvl.data.foreach_set("uv", np.array(uvs, dtype=np.float32).ravel())
    ca = me.color_attributes.new("mc_shade", "FLOAT_COLOR", "CORNER")
    ca.data.foreach_set("color", np.array(cols, dtype=np.float32).ravel())
    ob = bpy.data.objects.new("m2b_preview", me)
    scn.collection.objects.link(ob)
    scn.world = world("m2b_preview_sky", (0.47, 0.65, 1.0, 1.0), 1.0)
    set_eevee(scn)
    scn.view_settings.view_transform = "Standard"
    return scn, np.array([tuple(v) for v in verts]), owner, len(d["elements"]), len(faces)


def light_source_scene(scn) -> None:
    for o in list(scn.objects):
        if o.type == "LIGHT":
            o.hide_render = True
    scn.world = world("m2b_source_sky", (0.42, 0.55, 0.72, 1.0), 0.55)

    def sun(name, energy, colour, rot):
        ld = bpy.data.lights.new(name, "SUN")
        ld.energy = energy
        ld.color = colour
        ld.angle = math.radians(3.0)
        o = bpy.data.objects.new(name, ld)
        scn.collection.objects.link(o)
        o.rotation_euler = [math.radians(a) for a in rot]

    sun("m2b_key", 3.0, (1.0, 0.93, 0.82), (48.0, 0.0, -40.0))
    sun("m2b_fill", 0.45, (0.72, 0.82, 1.0), (65.0, 0.0, 42.0))
    sun("m2b_rim", 1.4, (1.0, 0.90, 0.76), (-55.0, 0.0, 160.0))
    set_eevee(scn)
    scn.view_settings.view_transform = "AgX"
    try:
        scn.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass
    scn.view_settings.exposure = -0.35


def camera(scn, target: Vector, direction: Vector, radius: float, lens: float = 50.0):
    cam = bpy.data.objects.get("m2b_camera")
    if cam is None:
        cam = bpy.data.objects.new("m2b_camera", bpy.data.cameras.new("m2b_camera"))
    if cam.name not in scn.collection.objects:
        scn.collection.objects.link(cam)
    cam.data.lens = lens
    cam.data.sensor_fit = "AUTO"
    half_fov = math.atan(18.0 / lens)
    dist = radius / math.sin(half_fov) * 1.08
    pos = target + direction.normalized() * dist
    cam.location = pos
    cam.rotation_euler = (target - pos).normalized().to_track_quat("-Z", "Y").to_euler()
    cam.data.clip_start = 0.01
    cam.data.clip_end = dist * 4.0 + 10.0
    scn.camera = cam


def render(scn, path: str, size: int, samples: int) -> None:
    if bpy.context.window is not None:
        bpy.context.window.scene = scn
    scn.render.resolution_x = scn.render.resolution_y = size
    scn.render.resolution_percentage = 100
    scn.render.image_settings.file_format = "PNG"
    scn.render.image_settings.color_mode = "RGB"
    scn.render.image_settings.compression = 100
    try:
        scn.eevee.taa_render_samples = samples
    except AttributeError:
        pass
    scn.render.filepath = path
    bpy.ops.render.render(write_still=True, scene=scn.name)


def write_png(path: str, rgb: np.ndarray) -> None:
    """8-bit RGB PNG (top row first) with per-row Paeth filtering and zlib level 9: much smaller than
    Blender's default Image.save() for renders with smooth gradients."""
    h, w, _ = rgb.shape
    a = rgb.astype(np.int16)
    left = np.zeros_like(a)
    left[:, 1:] = a[:, :-1]
    up = np.zeros_like(a)
    up[1:] = a[:-1]
    ul = np.zeros_like(a)
    ul[1:, 1:] = a[:-1, :-1]
    p = left + up - ul
    pa, pb, pc = np.abs(p - left), np.abs(p - up), np.abs(p - ul)
    pred = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, ul))
    filt = ((a - pred) % 256).astype(np.uint8).reshape(h, w * 3)
    raw = np.concatenate([np.full((h, 1), 4, dtype=np.uint8), filt], axis=1).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
        f.write(chunk(b"IEND", b""))


def side_by_side(left: str, right: str, out: str, gap: int = 6) -> None:
    """Compose two renders (left | right) and re-save all three compactly."""
    imgs = []
    for path in (left, right):
        im = bpy.data.images.load(path)
        px = np.array(im.pixels[:], dtype=np.float32).reshape(im.size[1], im.size[0], 4)
        bpy.data.images.remove(im)
        rgb = np.flipud(np.clip(np.round(px[:, :, :3] * 255.0), 0, 255).astype(np.uint8))
        write_png(path, rgb)
        imgs.append(rgb)
    h = max(i.shape[0] for i in imgs)
    sep = np.full((h, gap, 3), 255, dtype=np.uint8)
    write_png(out, np.concatenate([imgs[0], sep, imgs[1]], axis=1))


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="preview")
    ap.add_argument("--bbmodel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", action="store_true", help="also render the loaded scene and compose side by side")
    ap.add_argument("--views", default="front,three_quarter,side")
    ap.add_argument("--focus", default="", help="comma-separated bone names to frame")
    ap.add_argument("--size", type=int, default=900)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--emissive-suffix", default="_glow")
    ap.add_argument("--samples", type=int, default=16)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    prefix = a.prefix or os.path.splitext(os.path.basename(a.bbmodel))[0]
    source = bpy.context.scene
    mc, pts, owner, n_el, n_faces = build_minecraft_scene(a.bbmodel, a.emissive_suffix)
    print(f"[preview] {n_el} elements, {n_faces} textured faces")
    if a.focus:
        want = set(a.focus.split(","))
        sel = np.array([owner[i // 4] in want for i in range(len(pts))])
        if not sel.any():
            raise SystemExit(f"--focus: no faces in bones {sorted(want)}")
        pts = pts[sel]
    lo, hi = pts.min(0), pts.max(0)
    target = Vector(((lo + hi) * 0.5).tolist())
    radius = float(np.linalg.norm(hi - lo)) * 0.5
    if a.source:
        light_source_scene(source)
    for view in a.views.split(","):
        direction = VIEWS[view]
        mc_png = os.path.join(a.out, f"{prefix}_{view}.png")
        camera(mc, target, direction, radius)
        render(mc, mc_png, a.size, a.samples)
        if a.source:
            src_png = os.path.join(a.out, f"{prefix}_{view}_source.png")
            camera(source, target, direction, radius)
            render(source, src_png, a.size, max(a.samples, 32))
            side_by_side(src_png, mc_png, os.path.join(a.out, f"{prefix}_{view}_compare.png"))
    print(f"[preview] wrote {a.out}")


if __name__ == "__main__":
    main()
