"""Smoke test: build the example scene, convert it twice (normal and tight budget) and validate the output.

    python tests/smoke_test.py --blender /path/to/blender
    python tests/smoke_test.py --validate model.bbmodel [--budget 20000]   # check an existing file only

Needs only the Python standard library (any Python 3.8+); Blender is started as a subprocess. The blender path
can also come from the BLENDER environment variable or PATH.

Checks for every output:
  * Blockbench 4.10 "free" JSON structure (meta, elements, outliner, textures), unique uuids, every element in
    exactly one group;
  * every element rotation is on a single axis, a multiple of 22.5 degrees and within [-45, 45];
  * textured faces x 2 <= triangle budget;
  * every UV rectangle lies inside its texture, textures are valid PNGs within max_atlas_size / max_textures;
  * bone extent: bones reaching further than the warning limit from their pivot are reported (and the check
    itself is tested on a synthetic model).
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACES = ("north", "east", "south", "west", "up", "down")


# ------------------------------------------------------------------------- validation
def _rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == 0:
        return ((1, 0, 0), (0, c, -s), (0, s, c))
    if axis == 1:
        return ((c, 0, s), (0, 1, 0), (-s, 0, c))
    return ((c, -s, 0), (s, c, 0), (0, 0, 1))


def _corners(e):
    lo, hi = e["from"], e["to"]
    pts = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    rot = e.get("rotation")
    if rot and any(abs(r) > 1e-9 for r in rot):
        axis = max(range(3), key=lambda i: abs(rot[i]))
        R = _rot(axis, rot[axis])
        o = e["origin"]
        out = []
        for p in pts:
            d = [p[i] - o[i] for i in range(3)]
            out.append(tuple(o[i] + sum(R[i][j] * d[j] for j in range(3)) for i in range(3)))
        pts = out
    return pts


def _png_size(data: bytes):
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return None
    return struct.unpack(">II", data[16:24])


def bone_extents(model):
    """{group name: max distance (px, per axis) of its own elements' corners from the group origin}."""
    by_uuid = {e["uuid"]: e for e in model["elements"]}
    out = {}

    def walk(g):
        o = g["origin"]
        ext = 0.0
        for c in g["children"]:
            if isinstance(c, str):
                e = by_uuid.get(c)
                if e is not None:
                    for p in _corners(e):
                        ext = max(ext, max(abs(p[i] - o[i]) for i in range(3)))
            else:
                walk(c)
        out[g["name"]] = ext

    for g in model["outliner"]:
        if isinstance(g, dict):
            walk(g)
    return out


def validate(model, budget=None, max_atlas=2048, max_textures=None, extent_limit=48.0):
    errors, warnings = [], []
    meta = model.get("meta", {})
    if meta.get("format_version") != "4.10":
        errors.append(f"meta.format_version is {meta.get('format_version')!r}, expected '4.10'")
    if meta.get("model_format") != "free":
        errors.append(f"meta.model_format is {meta.get('model_format')!r}, expected 'free'")
    if meta.get("box_uv") is not False:
        errors.append("meta.box_uv must be false")
    for key, typ in (("name", str), ("resolution", dict), ("elements", list), ("outliner", list), ("textures", list), ("animations", list)):
        if not isinstance(model.get(key), typ):
            errors.append(f"top-level '{key}' missing or not a {typ.__name__}")
    if errors:
        return errors, warnings, {}

    textures = model["textures"]
    tex_size = {}
    for i, t in enumerate(textures):
        src = t.get("source", "")
        if not src.startswith("data:image/png;base64,"):
            errors.append(f"texture {i}: source is not an embedded PNG")
            continue
        size = _png_size(base64.b64decode(src.split(",", 1)[1]))
        if size is None:
            errors.append(f"texture {i}: invalid PNG data")
            continue
        if size != (t["width"], t["height"]):
            errors.append(f"texture {i}: PNG is {size}, JSON says {(t['width'], t['height'])}")
        if max(size) > max_atlas:
            errors.append(f"texture {i}: {size} exceeds max_atlas_size {max_atlas}")
        tex_size[i] = (t.get("uv_width", t["width"]), t.get("uv_height", t["height"]))
    if max_textures is not None and len(textures) > max_textures:
        errors.append(f"{len(textures)} textures > max_textures {max_textures}")

    uuids = set()
    textured = 0
    rotated = 0
    for e in model["elements"]:
        n = e.get("name", "?")
        if e.get("type", "cube") != "cube":
            errors.append(f"{n}: type {e.get('type')!r}")
        if e.get("uuid") in uuids:
            errors.append(f"{n}: duplicate uuid")
        uuids.add(e.get("uuid"))
        if e.get("box_uv") not in (False, None):
            errors.append(f"{n}: box_uv must be false")
        lo, hi = e.get("from"), e.get("to")
        if not (isinstance(lo, list) and isinstance(hi, list) and len(lo) == 3 and len(hi) == 3):
            errors.append(f"{n}: bad from/to")
            continue
        if any(lo[i] > hi[i] + 1e-6 for i in range(3)):
            errors.append(f"{n}: from > to")
        rot = e.get("rotation")
        if rot is not None:
            nz = [r for r in rot if abs(r) > 1e-9]
            if len(nz) > 1:
                errors.append(f"{n}: rotation on more than one axis {rot}")
            for r in nz:
                if abs(r / 22.5 - round(r / 22.5)) > 1e-6 or abs(r) > 45.0 + 1e-6:
                    errors.append(f"{n}: rotation {r} is not a multiple of 22.5 within [-45, 45]")
            rotated += bool(nz)
        faces = e.get("faces", {})
        if set(faces) != set(FACES):
            errors.append(f"{n}: faces must list all six directions")
        mine = 0
        for f, fv in faces.items():
            tex = fv.get("texture")
            if tex is None:
                continue
            mine += 1
            if not isinstance(tex, int) or tex not in tex_size:
                errors.append(f"{n}.{f}: texture {tex!r} does not exist")
                continue
            w, h = tex_size[tex]
            u = fv.get("uv", [])
            if len(u) != 4 or min(u[0], u[2]) < 0 or max(u[0], u[2]) > w or min(u[1], u[3]) < 0 or max(u[1], u[3]) > h:
                errors.append(f"{n}.{f}: uv {u} outside texture {w}x{h}")
        if mine == 0:
            warnings.append(f"{n}: element without textured faces")
        textured += mine

    seen = {}

    def walk(g, path):
        for key in ("name", "origin", "children", "uuid"):
            if key not in g:
                errors.append(f"group {path}: missing '{key}'")
                return
        for c in g["children"]:
            if isinstance(c, str):
                seen[c] = seen.get(c, 0) + 1
            elif isinstance(c, dict):
                walk(c, path + "/" + c.get("name", "?"))
            else:
                errors.append(f"group {path}: bad child {c!r}")

    for g in model["outliner"]:
        if isinstance(g, dict):
            walk(g, g.get("name", "?"))
        else:
            seen[g] = seen.get(g, 0) + 1
    missing = uuids - set(seen)
    if missing:
        errors.append(f"{len(missing)} elements are not in any group")
    if any(v > 1 for v in seen.values()):
        errors.append("an element is listed in more than one group")
    if set(seen) - uuids:
        errors.append("outliner references unknown element uuids")

    triangles = 2 * textured
    if budget is not None and triangles > budget:
        errors.append(f"{triangles} triangles (2 x {textured} textured faces) > budget {budget}")

    extents = bone_extents(model)
    for name, ext in sorted(extents.items()):
        if ext > extent_limit:
            warnings.append(f"bone '{name}' reaches {ext:.1f} px from its pivot (> {extent_limit:g} px)")

    stats = {"elements": len(model["elements"]), "textured_faces": textured, "triangles": triangles,
             "rotated_elements": rotated, "bones": len(extents), "textures": [tex_size[i] for i in sorted(tex_size)],
             "max_bone_extent_px": round(max(extents.values(), default=0.0), 2)}
    return errors, warnings, stats


def extent_check_selftest():
    """The bone-extent warning must fire for a bone reaching 60 px and stay quiet for one reaching 10 px."""
    def el(uid, lo, hi):
        return {"name": uid, "uuid": uid, "type": "cube", "box_uv": False, "from": lo, "to": hi, "origin": [0, 0, 0],
                "faces": {f: {"uv": [0, 0, 1, 1], "texture": 0 if f == "north" else None} for f in FACES}}
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + struct.pack(">II", 16, 16) + b"\x08\x06\x00\x00\x00").decode()
    model = {
        "meta": {"format_version": "4.10", "model_format": "free", "box_uv": False}, "name": "t",
        "resolution": {"width": 16, "height": 16}, "animations": [],
        "textures": [{"id": "0", "width": 16, "height": 16, "uv_width": 16, "uv_height": 16, "source": "data:image/png;base64," + png}],
        "elements": [el("a", [0, 0, 0], [10, 10, 0]), el("b", [50, 0, 0], [60, 10, 0])],
        "outliner": [{"name": "root", "origin": [0, 0, 0], "uuid": "r", "children": [
            {"name": "small", "origin": [0, 0, 0], "uuid": "g1", "children": ["a"]},
            {"name": "large", "origin": [0, 0, 0], "uuid": "g2", "children": ["b"]}]}],
    }
    errors, warnings, _ = validate(model, budget=100)
    assert not errors, errors
    assert any("'large'" in w for w in warnings), warnings
    assert not any("'small'" in w for w in warnings), warnings


# ------------------------------------------------------------------------- driver
def find_blender(arg):
    for cand in (arg, os.environ.get("BLENDER"), shutil.which("blender")):
        if cand and os.path.exists(cand):
            return cand
    raise SystemExit("Blender not found: pass --blender PATH or set BLENDER")


def run(cmd, label):
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = p.stdout + p.stderr
    if p.returncode != 0 or "Traceback" in out:
        print(out[-6000:])
        raise SystemExit(f"FAIL: {label} (exit {p.returncode})")
    print(f"  {label}: ok ({time.time() - t:.0f}s)")
    return out


def check(path, cfg, budget, label):
    with open(path, encoding="utf-8") as f:
        model = json.load(f)
    errors, warnings, stats = validate(model, budget=budget, max_atlas=cfg.get("max_atlas_size", 2048),
                                       max_textures=cfg.get("max_textures"),
                                       extent_limit=cfg.get("bone_extent_warn_px", 48.0))
    print(f"  {label}: {stats}")
    for w in warnings:
        print(f"    warning: {w}")
    for e in errors[:30]:
        print(f"    ERROR: {e}")
    return not errors, stats, warnings


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blender", default="")
    ap.add_argument("--out", default="", help="work folder (default: a temporary folder, removed afterwards)")
    ap.add_argument("--validate", default="", help="only validate this .bbmodel")
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--tight-budget", type=int, default=1400)
    a = ap.parse_args()

    extent_check_selftest()
    print("bone extent check self-test: ok")
    if a.validate:
        ok, _, _ = check(a.validate, {}, a.budget, os.path.basename(a.validate))
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1

    blender = find_blender(a.blender)
    work = a.out or tempfile.mkdtemp(prefix="m2b_smoke_")
    os.makedirs(work, exist_ok=True)
    cfg_path = os.path.join(ROOT, "examples", "example_config.json")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    blend = os.path.join(work, "example.blend")
    convert = os.path.join(ROOT, "mesh2bbmodel", "convert.py")
    ok = True
    try:
        run([blender, "-b", "--factory-startup", "-P", os.path.join(ROOT, "examples", "make_example_scene.py"), "--", "--out", blend],
            "build example scene")

        out1 = os.path.join(work, "example.bbmodel")
        run([blender, "-b", blend, "-P", convert, "--", "--config", cfg_path, "--out", out1, "--strict"], "convert (config budget)")
        good, stats, _ = check(out1, cfg, cfg["triangle_budget"], "example.bbmodel")
        ok &= good
        with open(os.path.splitext(out1)[0] + "_report.json", encoding="utf-8") as f:
            rep = json.load(f)
        if rep["triangles"] != stats["triangles"]:
            print(f"    ERROR: report says {rep['triangles']} triangles, file has {stats['triangles']}")
            ok = False
        modes = {b["mode"] for b in rep["bones"]}
        for m in ("voxel", "card", "ring", "boxes"):
            if m not in modes:
                print(f"    ERROR: mode '{m}' not exercised by the example")
                ok = False
        if stats["rotated_elements"] == 0:
            print("    ERROR: no rotated elements (rings, slabs and cards should produce some)")
            ok = False

        out2 = os.path.join(work, "example_tight.bbmodel")
        run([blender, "-b", blend, "-P", convert, "--", "--config", cfg_path, "--out", out2, "--strict",
             "--triangle-budget", str(a.tight_budget), "--bake-samples", "4"], f"convert (tight budget {a.tight_budget})")
        good, stats2, _ = check(out2, cfg, a.tight_budget, "example_tight.bbmodel")
        ok &= good
        with open(os.path.splitext(out2)[0] + "_report.json", encoding="utf-8") as f:
            rep2 = json.load(f)
        coarse = [b["name"] for b in rep2["bones"] if b["voxel_px"] and any(
            b["name"] == c["name"] and b["voxel_px"] > c["voxel_px"] for c in rep["bones"])]
        if not coarse:
            print("    ERROR: tight budget did not coarsen any voxel bone")
            ok = False
        else:
            print(f"  coarsened under the tight budget: {', '.join(coarse)}")
    finally:
        if not a.out:
            shutil.rmtree(work, ignore_errors=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
