"""Build the example scene from Blender primitives and procedural geometry only (no external assets).

    blender -b --factory-startup -P examples/make_example_scene.py -- --out example.blend

Contents (1 Blender unit = 1 Minecraft block):
  Column     fluted column with a torus moulding and four slanted cornice slabs   -> voxel (static) + slanted slabs
  Bust       Suzanne on a small pedestal, smoothed by a Subdivision modifier      -> voxel, fine, cavity bake
  Ring       floating gold band around the shaft                                   -> ring (32 segments)
  Ring_glow  eight glowing studs on the ring                                       -> boxes, emissive (name suffix)
  Branch     a rotated twig growing out of the shaft                               -> voxel in a rotated bone frame
  Leaves     flat leaves at the twig's tip (mode set by a custom property)        -> alpha cards
  Ground     a plane that only casts ambient occlusion                             -> skip
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector


# ------------------------------------------------------------------ materials
def principled(name, colour, metallic=0.0, roughness=0.6, emission=None, noise=None):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:  # Blender < 5: node trees are opt-in
        m.use_nodes = True
    nt = m.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        nt.nodes.clear()
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 3.0
    if noise is not None:  # (scale, darker colour): procedural colour variation
        scale, dark = noise
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = scale
        tex.inputs["Detail"].default_value = 6.0
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.35
        ramp.color_ramp.elements[0].color = (*dark, 1.0)
        ramp.color_ramp.elements[1].position = 0.7
        ramp.color_ramp.elements[1].color = (*colour, 1.0)
        nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def attribute_material(name, attribute):
    m = principled(name, (0.3, 0.6, 0.2), roughness=0.7)
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = attribute
    nt.links.new(at.outputs["Color"], bsdf.inputs["Base Color"])
    return m


# ------------------------------------------------------------------ geometry builders
class MeshBuilder:
    def __init__(self):
        self.verts = []
        self.faces = []
        self.face_tag = []

    def add(self, verts, faces, tag=0):
        base = len(self.verts)
        self.verts.extend([tuple(map(float, v)) for v in verts])
        self.faces.extend([tuple(base + i for i in f) for f in faces])
        self.face_tag.extend([tag] * len(faces))

    def box(self, lo, hi, tag=0, transform=None):
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        if transform is not None:
            v = [tuple(transform @ Vector(p)) for p in v]
        f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        self.add(v, f, tag)

    def lathe(self, radius_fn, z0, z1, n_theta, n_z, cap=True, tag=0):
        """Surface of revolution about Z with radius_fn(theta, z)."""
        v = []
        for j in range(n_z + 1):
            z = z0 + (z1 - z0) * j / n_z
            for i in range(n_theta):
                t = 2.0 * math.pi * i / n_theta
                r = radius_fn(t, z)
                v.append((r * math.cos(t), r * math.sin(t), z))
        f = []
        for j in range(n_z):
            for i in range(n_theta):
                a = j * n_theta + i
                b = j * n_theta + (i + 1) % n_theta
                f.append((a, b, b + n_theta, a + n_theta))
        if cap:
            v.append((0.0, 0.0, z0))
            v.append((0.0, 0.0, z1))
            cb, ct = len(v) - 2, len(v) - 1
            top = n_z * n_theta
            for i in range(n_theta):
                f.append((cb, (i + 1) % n_theta, i))
                f.append((ct, top + i, top + (i + 1) % n_theta))
        self.add(v, f, tag)

    def torus(self, major, minor, z, n_major=96, n_minor=16, tag=0):
        v = []
        for i in range(n_major):
            a = 2.0 * math.pi * i / n_major
            for j in range(n_minor):
                b = 2.0 * math.pi * j / n_minor
                r = major + minor * math.cos(b)
                v.append((r * math.cos(a), r * math.sin(a), z + minor * math.sin(b)))
        f = []
        for i in range(n_major):
            for j in range(n_minor):
                a = i * n_minor + j
                b = i * n_minor + (j + 1) % n_minor
                c = ((i + 1) % n_major) * n_minor + (j + 1) % n_minor
                d = ((i + 1) % n_major) * n_minor + j
                f.append((a, b, c, d))
        self.add(v, f, tag)

    def to_object(self, name, location=(0, 0, 0), rotation=(0, 0, 0), tag_attribute=None):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.verts, [], self.faces)
        me.validate()
        if tag_attribute:
            at = me.attributes.new(tag_attribute, "INT", "FACE")
            at.data.foreach_set("value", np.array(self.face_tag, dtype=np.int32))
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        ob.location = location
        ob.rotation_euler = rotation
        return ob


def leaf(builder, centre, angle, length, width, n_u, n_v, depth):
    """Flat elliptic leaf in the XZ plane (facing -Y), base at `centre`, pointing at `angle` (radians)."""
    ca, sa = math.cos(angle), math.sin(angle)
    v, col = [], []
    for i in range(n_u):
        u = i / (n_u - 1)
        w = width * 0.5 * max(math.sin(math.pi * u) ** 0.8, 0.06)
        for j in range(n_v):
            s = -1.0 + 2.0 * j / (n_v - 1)
            x, z = u * length, s * w
            v.append((centre[0] + x * ca - z * sa, centre[1] + depth + 0.004 * s * s, centre[2] + x * sa + z * ca))
            vein = math.exp(-(s * 6.0) ** 2)
            col.append((0.16 + 0.10 * u - 0.08 * vein, 0.42 + 0.18 * abs(s) - 0.10 * vein, 0.08 + 0.04 * u, 1.0))
    f = []
    for i in range(n_u - 1):
        for j in range(n_v - 1):
            a = i * n_v + j
            f.append((a, a + 1, a + n_v + 1, a + n_v))
    builder.add(v, f)
    return col


# ------------------------------------------------------------------ scene
def build(out_path: str) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.name = "example"

    stone = principled("Stone", (0.78, 0.74, 0.66), noise=(9.0, (0.52, 0.48, 0.42)))
    marble = principled("Marble", (0.90, 0.88, 0.84), roughness=0.4, noise=(4.0, (0.70, 0.70, 0.74)))
    gold = principled("Gold", (1.0, 0.70, 0.22), metallic=1.0, roughness=0.3)
    glow = principled("Glow", (0.35, 0.95, 1.0), emission=(0.35, 0.95, 1.0))
    bark = principled("Bark", (0.34, 0.22, 0.12), noise=(30.0, (0.18, 0.11, 0.06)))
    leaf_mat = attribute_material("Leaf", "leaf_colour")
    ground_mat = principled("Ground", (0.30, 0.34, 0.27))

    # Ground (skipped by the converter; only occludes during the bake)
    g = MeshBuilder()
    g.add([(-2.5, -2.5, 0), (2.5, -2.5, 0), (2.5, 2.5, 0), (-2.5, 2.5, 0)], [(0, 1, 2, 3)])
    ground = g.to_object("Ground")
    ground.data.materials.append(ground_mat)

    # Column: plinth, step, torus moulding, fluted shaft, slanted cornice slabs (tagged), capital
    c = MeshBuilder()
    c.box((-0.5, -0.5, 0.0), (0.5, 0.5, 0.25))
    c.box((-0.42, -0.42, 0.25), (0.42, 0.42, 0.34))
    c.torus(0.33, 0.05, 0.38)
    flutes = 20
    c.lathe(lambda t, z: 0.30 - 0.028 * max(0.0, math.cos(flutes * t)) ** 0.6 * (1.0 if 0.48 < z < 1.80 else 0.0),
            0.34, 1.86, 240, 60)
    for k in range(4):  # four slabs sloping out at 45 degrees, one id each
        yaw = Matrix.Rotation(math.radians(90.0 * k), 4, "Z")
        tilt = Matrix.Translation((0.0, -0.31, 1.86)) @ Matrix.Rotation(math.radians(-45.0), 4, "X")
        c.box((-0.44, -0.20, -0.02), (0.44, 0.0, 0.02), tag=k + 1, transform=yaw @ tilt)
    c.box((-0.5, -0.5, 2.0), (0.5, 0.5, 2.15))
    column = c.to_object("Column", tag_attribute="m2b_slant")
    column.data.materials.append(stone)

    # Bust: pedestal + Suzanne, smoothed by a modifier (the converter applies modifiers)
    bm = bmesh.new()
    bmesh.ops.create_monkey(bm, matrix=Matrix.Translation((0.0, 0.0, 0.34)) @ Matrix.Scale(0.27, 4))
    bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=0.2, radius2=0.16, depth=0.12,
                          matrix=Matrix.Translation((0.0, 0.0, 0.06)))
    me = bpy.data.meshes.new("Bust")
    bm.to_mesh(me)
    bm.free()
    bust = bpy.data.objects.new("Bust", me)
    scn.collection.objects.link(bust)
    bust.location = (0.0, 0.0, 2.15)
    bust.data.materials.append(marble)
    for p in bust.data.polygons:
        p.use_smooth = True
    mod = bust.modifiers.new("Subdivision", "SUBSURF")
    mod.levels = mod.render_levels = 2

    # Ring: a gold band (a closed annulus) centred on its origin
    r = MeshBuilder()
    n = 128
    rin, rout, h = 0.38, 0.44, 0.05
    v = []
    for i in range(n):
        t = 2.0 * math.pi * i / n
        for rr, zz in ((rin, -h), (rout, -h), (rout, h), (rin, h)):
            v.append((rr * math.cos(t), rr * math.sin(t), zz))
    f = []
    for i in range(n):
        a, b = i * 4, ((i + 1) % n) * 4
        for k in range(4):
            f.append((a + k, b + k, b + (k + 1) % 4, a + (k + 1) % 4))
    r.add(v, f)
    ring = r.to_object("Ring", location=(0.0, 0.0, 1.25))
    ring.data.materials.append(gold)

    # Ring_glow: eight studs on the ring's outer face (same origin as the ring)
    s = MeshBuilder()
    for k in range(8):
        t = math.radians(45.0 * k)
        rot = Matrix.Rotation(t, 4, "Z")
        s.box((rout - 0.01, -0.035, -0.035), (rout + 0.035, 0.035, 0.035), transform=rot)
    studs = s.to_object("Ring_glow", location=(0.0, 0.0, 1.25))
    studs.data.materials.append(glow)

    # Branch: a twig along its local -X axis; the object is rotated, so its bone frame is rotated too
    b = MeshBuilder()
    b.lathe(lambda t, z: 0.035 - 0.012 * z / 0.7, 0.0, 0.7, 24, 12)
    for i in range(len(b.verts)):  # lathe runs along Z: lay it along -X
        x, y, z = b.verts[i]
        b.verts[i] = (-z, y, x)
    branch = b.to_object("Branch", location=(-0.27, 0.0, 1.55), rotation=(0.0, math.radians(30.0), 0.0))
    branch.data.materials.append(bark)

    # Leaves: flat leaves in the twig's plane at its tip (vertical plane facing -Y)
    tip = Matrix.Translation((-0.27, 0.0, 1.55)) @ Euler((0.0, math.radians(30.0), 0.0)).to_matrix().to_4x4() @ Vector((-0.7, 0.0, 0.0))
    lv = MeshBuilder()
    colours = []
    specs = [  # (angle deg, length, width, n_u, n_v, depth)
        (150, 0.34, 0.13, 20, 9, 0.00), (195, 0.32, 0.12, 20, 9, 0.012),
        (100, 0.17, 0.07, 10, 5, 0.005), (125, 0.16, 0.06, 10, 5, 0.008), (175, 0.18, 0.07, 10, 5, 0.016),
        (215, 0.16, 0.06, 10, 5, 0.006), (240, 0.15, 0.06, 10, 5, 0.010), (80, 0.14, 0.05, 10, 5, 0.014),
        (260, 0.14, 0.05, 10, 5, 0.004),
    ]
    for ang, ln, wd, nu, nv, dp in specs:
        colours += leaf(lv, (0.0, 0.0, 0.0), math.radians(ang), ln, wd, nu, nv, -0.06 + dp)
    leaves = lv.to_object("Leaves", location=tuple(tip))
    ca = leaves.data.color_attributes.new("leaf_colour", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.array(colours, dtype=np.float32).ravel())
    leaves.data.materials.append(leaf_mat)
    leaves["m2b_mode"] = "card"  # set by a custom property instead of the config file

    # parents (keep world transforms): bones follow the Blender hierarchy unless the config says otherwise
    bpy.context.view_layer.update()
    for child, parent in ((bust, column), (ring, column), (studs, ring), (branch, column), (leaves, branch)):
        mw = child.matrix_world.copy()
        child.parent = parent
        child.matrix_world = mw
    bpy.context.view_layer.update()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out_path))
    print(f"[make_example_scene] saved {out_path}")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "example.blend"))
    build(ap.parse_args(argv).out)


if __name__ == "__main__":
    main()
