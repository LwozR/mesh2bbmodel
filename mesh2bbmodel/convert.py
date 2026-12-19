"""mesh2bbmodel entry point. Run inside Blender:

    blender -b scene.blend -P mesh2bbmodel/convert.py -- --config config.json --out model.bbmodel

Options (after `--`):
    --config PATH    JSON config (optional; custom properties alone also work)
    --out PATH       output .bbmodel (required)
    --scene NAME     scene to convert (default: the active scene)
    --report PATH    JSON report (default: <out>_report.json)
    --strict         exit with code 2 if the model is over the triangle budget
    --triangle-budget N, --bake-samples N   override the config values

The .blend file is never saved; every temporary object, material, image and setting is removed or restored.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from typing import Dict, List, Optional

if __package__ in (None, ""):
    # run as a script (blender -P): make the package importable from the repository root
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix  # noqa: E402

from mesh2bbmodel import __version__  # noqa: E402
from mesh2bbmodel.atlas import atlas_png_bytes, face_records, layout_atlases  # noqa: E402
from mesh2bbmodel.bake import BakeEnvironment, BakeSource  # noqa: E402
from mesh2bbmodel.bbmodel import element_corners, element_json, model_json, outliner, texture_json  # noqa: E402
from mesh2bbmodel.bones import Bone, compute_transforms  # noqa: E402
from mesh2bbmodel.budget import fit_budget, total_triangles  # noqa: E402
from mesh2bbmodel.cards import component_cards, set_card_frame, single_card  # noqa: E402
from mesh2bbmodel.common import M_BL2MC, M_MC2BL, PX_PER_BLOCK, axis_rot, face_points, lin2srgb, log, mesh_triangles  # noqa: E402
from mesh2bbmodel.config import load_config, object_settings  # noqa: E402
from mesh2bbmodel.greedy import extract_faces, rect_to_element  # noqa: E402
from mesh2bbmodel.rings import box_components, ring_elements  # noqa: E402
from mesh2bbmodel.voxelize import build_global_grid, voxelize_all, voxelize_bone  # noqa: E402


# --------------------------------------------------------------------------- scene -> bones
def collect_objects(scn, cfg) -> List[tuple]:
    entries = []
    for obj in scn.objects:
        if obj.type != "MESH":
            continue
        s = object_settings(cfg, obj)
        if s is not None:
            entries.append((obj, s))
    seen: Dict[str, str] = {}
    for obj, s in entries:
        if s["bone"] in seen:
            raise ValueError(f"objects '{seen[s['bone']]}' and '{obj.name}' both map to bone '{s['bone']}'")
        seen[s["bone"]] = obj.name
    bone_of = {obj.name: s["bone"] for obj, s in entries}
    for obj, s in entries:
        if not s["parent"]:
            p = obj.parent
            while p is not None and p.name not in bone_of:
                p = p.parent
            s["parent"] = bone_of[p.name] if p is not None else ""
        elif s["parent"] not in seen:
            log(f"warning: '{obj.name}': parent bone '{s['parent']}' does not exist; using the root")
            s["parent"] = ""
    # cycles
    parent = {s["bone"]: s["parent"] for _, s in entries}
    for start in parent:
        path, cur = set(), start
        while cur:
            if cur in path:
                raise ValueError(f"bone parent cycle through '{cur}'")
            path.add(cur)
            cur = parent.get(cur, "")
    return entries


def working_copy(obj, scn, depsgraph):
    """Mesh with modifiers applied, as a separate temporary object (the user's data is never edited)."""
    ev = obj.evaluated_get(depsgraph)
    me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=depsgraph)
    cp = bpy.data.objects.new("_m2b_" + obj.name, me)
    scn.collection.objects.link(cp)
    cp.matrix_world = obj.matrix_world.copy()
    for i, slot in enumerate(obj.material_slots):
        if i < len(cp.material_slots) and slot.link == "OBJECT":
            cp.material_slots[i].link = "OBJECT"
            cp.material_slots[i].material = slot.material
    return cp


def build_bones(entries, scn, cfg) -> List[Bone]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    grid = float(cfg["global_grid_px"])
    suffix = cfg["emissive_suffix"]
    bones = []
    for obj, s in entries:
        cp = working_copy(obj, scn, depsgraph)
        mw = obj.matrix_world
        _, rot, _ = mw.decompose()
        bones.append(Bone(s["bone"], cp, s, s["parent"], mw.translation, rot.to_matrix(), grid_px=grid, emissive_suffix=suffix))
    rings32 = [b for b in bones if b.mode == "ring" and int(b.s["ring_segments"]) == 32]
    if rings32 and len(bones) + len(rings32) > int(cfg["max_bones"]):
        log(f"warning: max_bones ({cfg['max_bones']}) leaves no room for ring offset bones; rings use 16 segments")
        rings32 = []
    for band in rings32:
        R_off = band.R_bl @ (M_MC2BL @ Matrix(axis_rot(1, 11.25).tolist()) @ M_BL2MC)
        s = dict(band.s)
        bones.append(Bone(f"{band.name}_offset", band.obj, s, band.name, band.pivot_bl, R_off, virtual=True,
                          grid_px=grid, emissive_suffix=suffix))
    return bones


# --------------------------------------------------------------------------- conversion
def convert(scn, cfg: dict, out_path: str, report_path: str) -> dict:
    t0 = time.time()
    model_name = cfg["model_name"] or os.path.splitext(os.path.basename(out_path))[0]
    warnings: List[str] = []

    def warn(msg: str) -> None:
        warnings.append(msg)
        log("warning: " + msg)

    for vl in scn.view_layers:
        vl.update()
    entries = collect_objects(scn, cfg)
    if not entries:
        raise ValueError("no mesh objects to convert (check the config / m2b_mode properties)")
    originals = [obj for obj, _ in entries]
    bones = build_bones(entries, scn, cfg)
    copies = list({id(b.obj): b.obj for b in bones}.values())
    by_name = {b.name: b for b in bones}
    log(f"{model_name}: {len(bones)} bones ({', '.join(f'{b.name}:{b.mode}' for b in bones)})")
    if len(bones) > int(cfg["max_bones"]):
        warn(f"{len(bones)} bones > max_bones {cfg['max_bones']}")

    try:
        for b in bones:
            if b.mode == "card":
                set_card_frame(b)
        compute_transforms(bones)

        ring_info: Dict[str, dict] = {}
        for b in bones:
            if b.mode == "ring" and not b.virtual:
                off = by_name.get(f"{b.name}_offset")
                off = off if off is not None and off.virtual else None
                ring_info[b.name] = ring_elements(b, off, 32 if off is not None else 16)
        for b in bones:
            if b.mode == "boxes":
                box_components(b, ring_info.get(b.parent))
        for b in bones:
            if b.mode == "card":
                tris = mesh_triangles(b.obj.data)
                if b.s["card_layout"] == "single":
                    single_card(b, tris)
                else:
                    component_cards(b, tris)
                log(f"  {b.name}: {len(b.special)} card(s)")

        grid = float(cfg["global_grid_px"])
        state = {}
        state["G"], state["Gmn"] = voxelize_all(bones, cfg)
        extract_faces(bones, state["G"], state["Gmn"], grid, cfg["ground_cull"])

        def rebuild(changed: List[Bone]) -> None:
            was_global = any(b.static for b in changed)
            for b in changed:
                voxelize_bone(b, cfg["ground_cull"])
            if was_global:
                state["G"], state["Gmn"] = build_global_grid(bones, grid)
                extract_faces(bones, state["G"], state["Gmn"], grid, cfg["ground_cull"])
            else:
                extract_faces(changed, state["G"], state["Gmn"], grid, cfg["ground_cull"])

        fits = fit_budget(bones, int(cfg["triangle_budget"]), rebuild)
        if not fits:
            warn(f"{total_triangles(bones)} triangles exceed triangle_budget {cfg['triangle_budget']}")
        for b in bones:
            if b.mode == "voxel":
                b.special = [rect_to_element(b, r) for r in b.rects] + b.slanted
        log(f"geometry done in {time.time() - t0:.1f}s: {total_triangles(bones)} triangles")

        # ---- atlases
        atlas_names: List[str] = []
        for b in bones:
            if b.special and b.texture not in atlas_names:
                atlas_names.append(b.texture)
        if len(atlas_names) > int(cfg["max_textures"]):
            raise ValueError(f"{len(atlas_names)} texture names ({', '.join(atlas_names)}) > max_textures {cfg['max_textures']}")
        records = face_records(bones, atlas_names)
        atlases = layout_atlases(records, atlas_names, int(cfg["max_atlas_size"]), bool(cfg["uniform_atlas_size"]))
        atlas_by_index = {a.index: a for a in atlases}

        # ---- bake and sample
        with BakeEnvironment(scn, originals) as env:
            sources: Dict[str, BakeSource] = {}
            for b in bones:
                mine = [r for r in records if r.bone is b]
                if not mine:
                    continue
                tb = time.time()
                if b.obj.name not in sources:
                    sources[b.obj.name] = BakeSource(by_name[b.name.removesuffix("_offset")] if b.virtual else b,
                                                     scn, env, int(cfg["bake_samples"]))
                src = sources[b.obj.name]
                R = np.array(b.R_mc)
                piv = np.array(b.pivot_mc)
                M_bl = np.array(M_MC2BL)

                def to_world(P, n, b=b, R=R, piv=piv, M_bl=M_bl):
                    if b.global_grid:
                        Pw, nw = P, n
                    else:
                        Pw, nw = P @ R.T + piv, R @ n
                    return (Pw / PX_PER_BLOCK) @ M_bl.T, M_bl @ nw

                colour: Dict[int, tuple] = {}
                groups: Dict[float, list] = {}
                for r in mine:
                    if r.element.sampling == "card":
                        continue
                    voxel = r.element.sampling == "voxel"
                    inset = 0.15 * b.voxel_px if voxel else 0.0
                    P, nl = face_points(r.element, r.face, r.tw, r.th, inset)
                    Pb, nb = to_world(P, nl)
                    depth = max(0.02, b.voxel_px / PX_PER_BLOCK) if voxel else (r.element.ray_depth or 0.03)
                    groups.setdefault(depth, []).append((r, Pb, np.repeat(nb[None, :], len(Pb), 0)))
                floor = float(b.s["shadow_floor"])
                for depth, items in groups.items():
                    Pall = np.concatenate([it[1] for it in items], 0)
                    Nall = np.concatenate([it[2] for it in items], 0)
                    c = src.colours(Pall, Nall, depth)
                    if b.mode == "voxel" and floor > 0:
                        c = np.maximum(c, floor * np.median(c, axis=0)[None, :])
                    start = 0
                    for r, Pb, _ in items:
                        colour[id(r)] = (c[start:start + len(Pb)], np.ones(len(Pb), dtype=bool))
                        start += len(Pb)
                card_recs = [r for r in mine if r.element.sampling == "card"]
                for r in card_recs:
                    P, nl = face_points(r.element, r.face, r.tw, r.th, 0.0)
                    Pb, nb = to_world(P, nl)
                    colour[id(r)] = src.card_colours((b.name, r.element.card), b.cards[r.element.card], Pb, nb,
                                                     float(b.s["card_ray_depth_px"]) / PX_PER_BLOCK)
                if card_recs:
                    hits = [colour[id(r)][0][colour[id(r)][1]] for r in card_recs if colour[id(r)][1].any()]
                    cfloor = float(b.s["card_shadow_floor"])
                    if hits and cfloor > 0:
                        med = np.median(np.concatenate(hits, 0), axis=0)
                        for r in card_recs:
                            c, a = colour[id(r)]
                            colour[id(r)] = (np.maximum(c, cfloor * med[None, :]), a)
                for r in mine:
                    atlas = atlas_by_index[r.atlas]
                    x0, y0, x1, y1 = r.uv
                    c, a = colour[id(r)]
                    atlas.pixels[y0:y1, x0:x1, :3] = lin2srgb(c).reshape(r.th, r.tw, 3)
                    atlas.pixels[y0:y1, x0:x1, 3] = a.reshape(r.th, r.tw).astype(np.float32)
                log(f"  {b.name}: {b.mode}, {len(b.special)} elements, {b.face_count()} faces, {time.time() - tb:.1f}s")

        # ---- JSON
        uv_of = {(id(r.element), r.face): r.uv + (r.atlas,) for r in records}
        elements = []
        for b in bones:
            b.json_elements = []
            for e in b.special:
                js = element_json(b, e, len(b.json_elements), uv_of)
                b.json_elements.append(js)
                elements.append(js)
        out_dir = os.path.dirname(os.path.abspath(out_path))
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(out_path))[0]
        textures = []
        for a in atlases:
            name, png = atlas_png_bytes(a, out_dir, base, bool(cfg["write_png"]))
            textures.append(texture_json(a.index, name, a.size, png))
        resolution = max((a.size for a in atlases), default=16)
        model = model_json(model_name, elements, outliner(bones, model_name), textures, resolution)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(model, f, ensure_ascii=False, separators=(",", ":"))
        log(f"wrote {out_path} ({os.path.getsize(out_path) / 1024:.0f} KB), {len(elements)} elements, "
            f"{total_triangles(bones)} triangles, {time.time() - t0:.1f}s")

        # ---- report
        limit = float(cfg["bone_extent_warn_px"])
        report = {"mesh2bbmodel": __version__, "model": model_name, "triangles": total_triangles(bones),
                  "triangle_budget": int(cfg["triangle_budget"]), "fits_budget": fits, "elements": len(elements),
                  "bones": [], "atlases": [], "warnings": warnings, "seconds": None}
        for a in atlases:
            mine = [r for r in records if r.atlas == a.index]
            report["atlases"].append({"name": a.name, "size": a.size, "faces": len(mine), "density_scale": a.scale,
                                      "fill": sum(r.tw * r.th for r in mine) / float(a.size * a.size)})
        for b in bones:
            extent = 0.0
            for js in b.json_elements:
                for c in element_corners(js):
                    extent = max(extent, float(np.max(np.abs(c - np.array(b.o_g)))))
            if extent > limit:
                warn(f"bone '{b.name}' reaches {extent:.1f} px from its pivot (> {limit:g}); split it or move the pivot")
            report["bones"].append({
                "name": b.name, "parent": b.parent, "mode": b.mode, "virtual": b.virtual, "emissive": b.emissive,
                "static_grid": b.global_grid, "pivot_px": [round(float(x), 3) for x in b.pivot_mc],
                "rotation_deg": [round(math.degrees(x), 3) for x in b.r_g.to_euler("XYZ")],
                "voxel_px": b.voxel_px if b.mode == "voxel" else None, "texture": b.texture,
                "texel_density": b.density * PX_PER_BLOCK, "elements": len(b.json_elements),
                "faces": b.face_count(), "triangles": b.triangles(), "max_extent_px": round(extent, 2),
            })
        report["seconds"] = round(time.time() - t0, 1)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        return report
    finally:
        for cp in copies:
            me = cp.data
            bpy.data.objects.remove(cp, do_unlink=True)
            if me.users == 0:
                bpy.data.meshes.remove(me)


def parse_args(argv: Optional[List[str]] = None):
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="mesh2bbmodel", description="Blender mesh -> ModelEngine .bbmodel")
    ap.add_argument("--config", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scene", default="")
    ap.add_argument("--report", default="")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--triangle-budget", type=int, default=0)
    ap.add_argument("--bake-samples", type=int, default=0)
    return ap.parse_args(argv)


def main() -> int:
    a = parse_args()
    cfg = load_config(a.config or None)
    if a.triangle_budget:
        cfg["triangle_budget"] = a.triangle_budget
    if a.bake_samples:
        cfg["bake_samples"] = a.bake_samples
    scn = bpy.data.scenes[a.scene] if a.scene else bpy.context.scene
    try:
        if bpy.context.window is not None:
            bpy.context.window.scene = scn
    except Exception:
        pass
    out = os.path.abspath(a.out)
    report_path = os.path.abspath(a.report) if a.report else os.path.splitext(out)[0] + "_report.json"
    report = convert(scn, cfg, out, report_path)
    if a.strict and not report["fits_budget"]:
        return 2
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    if code:
        sys.exit(code)
