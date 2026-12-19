# mesh2bbmodel

Convert high-detail Blender meshes into ModelEngine / Blockbench `.bbmodel` files for Minecraft: Java Edition.

![Source scene (left) and the converted model with Minecraft shading (right)](docs/example_compare.png)

*Left: the example scene in Blender. Right: the generated `.bbmodel` (2,098 triangles), rendered the way Minecraft
shades it by `tools/preview.py`.*

## What it does

You model (or sculpt) in Blender as usual, with one mesh object per animated part. mesh2bbmodel turns each object
into a ModelEngine bone and rebuilds its surface from elements that Java Edition can draw, then bakes the look
of the high-poly source into a texture atlas. It never edits or saves your `.blend` file.

## Why a converter is needed

Java Edition renders models built from **boxes only** (cuboid elements). Each element can be rotated about **one
axis** only, by **-45, -22.5, 0, 22.5 or 45 degrees**. ModelEngine builds on these item models, so a free-form mesh
cannot be imported as it is, and a plain voxelization quickly runs into tens of thousands of elements. mesh2bbmodel
keeps the element count low and keeps every element within those rules.

## Method

- **Voxels in the bone's own frame.** Each voxel object is voxelized after it is moved into its bone frame (pivot
  and rotation), so a rotated part still lines up with the grid. Enclosed volumes are filled by flood-filling the
  outside.
- **Greedy faces.** Only visible voxel faces are kept. Faces pointing the same way are merged into rectangles, and
  each rectangle becomes a **zero-thickness element with one textured face**; its other five faces are `null`, so
  1 element = 2 triangles. Static bones also hide faces against each other on a shared grid, and can drop faces
  resting on the ground.
- **Slanted flat faces (22.5 degree rule).** Faces tagged with an integer face attribute become one rotated flat
  element per slab when the slab fits a single-axis rotation by a multiple of 22.5 degrees. Slabs that do not fit
  stay voxels, so the result is never wrong, only coarser.
- **Analytic rings and cylinders.** A band around the bone's axis is rebuilt as a regular polygon of box segments,
  each turned by a multiple of 22.5 degrees. With 32 segments, the odd segments sit on a virtual child bone turned
  by 11.25 degrees.
- **Alpha cards.** Thin parts such as feathers and leaves become flat, double-sided cards in the part's plane,
  turned in-plane by multiples of 22.5 degrees. Their alpha comes from rays cast onto the source geometry.
- **Bake from the high-poly mesh.** Cycles bakes base colour times sky visibility (soft ambient occlusion, no
  directional light). An optional cavity map darkens creases further. Each texel then finds the visible outer
  surface of the source with a BVH ray.
- **Atlas packing.** Every textured face gets its own rectangle, shelf-packed into the smallest power-of-two atlas
  (up to `max_atlas_size`, scaled down if needed).
- **Triangle budget.** Triangles are counted as 2 × textured faces. Voxel bones are coarsened step by step, in
  priority order, until the model fits.
- **Blockbench 4.10 "free" format** with `box_uv: false`, pixel UVs, embedded PNG textures and a bone hierarchy
  that follows your parenting.

## Install

- Blender, tested with **5.3.1**. No extra Python packages: Blender's bundled Python and numpy are enough.
- Clone or download this repository. There is nothing to install into Blender.

## Usage

```sh
blender -b scene.blend -P mesh2bbmodel/convert.py -- --config config.json --out model.bbmodel
```

Run it from the repository root, or give the full path to `convert.py`. The run writes three things:

- `model.bbmodel`, with its textures embedded;
- `model_<atlas>.png`, a copy of each atlas;
- `model_report.json`, with per-bone triangles, voxel sizes, extents and warnings.

| Option | Meaning |
| --- | --- |
| `--config PATH` | JSON config (optional; custom properties alone are enough) |
| `--out PATH` | output `.bbmodel` (required) |
| `--scene NAME` | scene to convert (default: the active scene) |
| `--report PATH` | report path (default: `<out>_report.json`) |
| `--strict` | exit with code 2 if the model is over the triangle budget |
| `--triangle-budget N`, `--bake-samples N` | override the config values |

### Try the example

The example scene is made only from Blender primitives and procedural geometry. It has a fluted column with
slanted cornice slabs, a Suzanne bust, a floating gold ring with glowing studs, and a twig with card leaves, so
every mode is used once.

```sh
blender -b --factory-startup -P examples/make_example_scene.py -- --out example.blend
blender -b example.blend -P mesh2bbmodel/convert.py -- --config examples/example_config.json --out example.bbmodel
blender -b example.blend -P tools/preview.py -- --bbmodel example.bbmodel --out previews --source
```

On an ordinary desktop CPU the conversion takes about 15–30 seconds. A full-size model with over a million source
triangles takes several minutes.

### Preview

`tools/preview.py` rebuilds the `.bbmodel` in Blender from the JSON and renders it with nearest-neighbour textures,
alpha cut-out, back-face culling and Minecraft's fixed face shading (up 1.0, north/south 0.8, east/west 0.6,
down 0.5). With `--source`, it also renders the loaded scene from the same cameras and writes `*_compare.png`
side by side.

Other options:

- `--views front,three_quarter,side,back,top`
- `--focus bone1,bone2`: frame only these bones
- `--size`, `--prefix`, `--emissive-suffix`

### Smoke test

```sh
python tests/smoke_test.py --blender /path/to/blender
```

The test builds the example and converts it twice: once with the config budget and once with a tight budget that
forces coarsening. It then validates both outputs:

- every element rotates on one axis, by a multiple of 22.5 degrees, within ±45;
- textured faces × 2 ≤ the budget;
- every UV lies inside its texture;
- the textures are valid PNGs within the size and count limits;
- the JSON has the Blockbench structure, and every element belongs to exactly one bone;
- the bone-extent warning works.

`--validate model.bbmodel` checks an existing file without Blender.

## Preparing a scene

- **1 Blender unit = 1 block = 16 px.** The model's front is Blender **-Y**, which becomes Minecraft -Z ("north").
  The model origin is the world origin.
- **One mesh object = one bone.** The **object origin is the pivot** and the **object rotation is the bone
  rotation**. Bone rotations can be anything; only elements are limited to 22.5 degree steps.
- **Hierarchy:** a bone's parent is its Blender parent object, if that object is converted. You can override it with
  `parent`.
- **Modifiers are applied** (on a temporary copy). Materials are baked through Cycles, so procedural and image
  textures both work. Metallic is set to 0 during the bake.
- **Slanted slabs:** add an integer face attribute named `m2b_slant` to a voxel object (the name is set by
  `slant_attribute`). Give each slab's faces its own id (1, 2, ...); 0 means a normal voxel surface.
- **Rings:** put the origin at the ring's centre. The ring axis is the object's local Z. The band is taken as the
  min/max radius and height of the mesh.
- **Boxes:** each connected component becomes one box. With `boxes_align: radial` (the default), each box is turned
  about the bone's axis to face it, which suits studs and buckles on a ring. Faces buried in a parent ring band
  are dropped.
- **Cards:** the whole object is one plane, found automatically (`card_plane: auto`) or taken from the object's
  local XY plane (`object`). Use one object per wing or leaf spray.
- **Static bones** (`static: true`) are bones that are never animated, such as architecture. Unrotated static voxel
  bones at the global grid size share one culling grid, so faces between them disappear. Do not mark a bone static
  if it will move.

## Configuration

Per-object settings come from three places, and later ones win:

1. `defaults` in the config file;
2. entries in `objects`: glob patterns in file order, then the exact object name;
3. custom properties on the object, named `m2b_<key>` (for example `m2b_mode = "card"`, `m2b_voxel_px = 0.5`).

A config entry with `"override_properties": true` beats the custom properties instead. Objects hidden from render
are skipped unless the config or a property names them. Keys starting with `_` are comments.

```json
{
  "model_name": "my_model",
  "triangle_budget": 12000,
  "defaults": { "mode": "voxel" },
  "objects": {
    "Wall*":  { "static": true },
    "Head":   { "voxel_px": 0.25, "texel_density": 128, "texture": "detail", "coarsen": false },
    "Wing.L": { "mode": "card", "texture": "detail" },
    "Halo":   { "mode": "ring", "ring_segments": 32 },
    "Helper": { "mode": "skip" }
  }
}
```

### Global settings

| Key | Default | Meaning |
| --- | --- | --- |
| `model_name` | output file name | root group and model name |
| `triangle_budget` | 20000 | maximum triangles (2 × textured faces) |
| `max_atlas_size` | 2048 | largest atlas; texel density is halved until everything fits |
| `max_textures` | 2 | maximum number of atlases (distinct `texture` names) |
| `max_bones` | 64 | bone limit; 32-segment rings fall back to 16 segments if their offset bones would not fit |
| `bake_samples` | 12 | Cycles samples for the AO bake |
| `global_grid_px` | 1.0 | voxel size of the shared static culling grid |
| `ground_cull` | false | static voxels below y = 0 and faces resting on it are dropped |
| `emissive_suffix` | `"_glow"` | bones whose name ends with this are baked as flat colour |
| `slant_attribute` | `"m2b_slant"` | face attribute that marks slanted slabs |
| `bone_extent_warn_px` | 48 | warn when a bone's elements reach further than this from its pivot |
| `uniform_atlas_size` | true | give every atlas the size of the largest one |
| `convert_unlisted` | true | convert mesh objects that no config entry or property mentions |
| `write_png` | true | also write the atlases as PNG files next to the `.bbmodel` |
| `defaults`, `objects` | `{}` | per-object settings (see below) |

### Per-object settings

| Key | Default | Meaning |
| --- | --- | --- |
| `mode` | `voxel` | `voxel`, `card`, `ring`, `boxes` or `skip` |
| `bone` | object name | bone name (lower-cased, non-alphanumerics become `_`) |
| `parent` | Blender parent | parent bone name |
| `texture` | `main` | atlas this bone is packed into |
| `voxel_px` | 1.0 | voxel size in Minecraft pixels (0.5 = twice the detail) |
| `texel_density` | 32 | texture pixels per block (16 = one texel per Minecraft pixel) |
| `static` | false | never animated: may share the static culling grid |
| `emissive` | false | bake colour only, no occlusion (also set by `emissive_suffix`) |
| `bake_ao` | true | bake sky occlusion into the colour |
| `bake_samples` | 0 | per-object samples (0 = global value) |
| `bake_target` | `auto` | `vertex` (dense meshes), `image` (temporary smart UVs) or `auto` |
| `cavity` | 0 | crease darkening: a strength 0..1, or a list of `[blur_iterations, strength]` pairs |
| `sharpen` | 0 | local contrast on baked vertex colours (vertex bake only) |
| `despeckle` | false | remove single voxels that have no face neighbour |
| `shadow_floor` | 0.38 | voxel texels are never darker than this × the bone's median colour |
| `coarsen` | true | the budget loop may enlarge `voxel_px` |
| `coarsen_priority` | 0 | lower numbers are coarsened first |
| `max_triangles` | 0 | per-bone budget (0 = none) |
| `ring_segments` | 32 | 16, or 32 (adds a virtual `<bone>_offset` child bone) |
| `boxes_align` | `radial` | `radial` or `local` |
| `card_layout` | `components` | `components` (one card per part or small group) or `single` (one card) |
| `card_plane` | `auto` | `auto` (best-fit plane) or `object` |
| `card_group_max` | 3 | small parts per card |
| `card_angle_tol` | 14 | max angle difference (degrees) for grouping parts |
| `card_depth_tol_px` | 0.3 | max depth difference for grouping parts |
| `card_merge_dist_px` | 3.2 | max distance between grouped parts |
| `card_large_vertices` | 100 | parts with more vertices get their own card, which sees the whole object |
| `card_margin_px` | 0.12 | border around each card |
| `card_ray_depth_px` | 3.2 | ray search distance from the card plane |
| `card_shadow_floor` | 0.62 | card texels are never darker than this × the median colour |
| `override_properties` | false | this config entry beats the object's custom properties |

## Triangle budget suggestions

Every textured face is a quad, which counts as two triangles. These are starting points, not hard limits:

- **Props and small mobs:** 1,000–4,000 triangles.
- **Large set pieces and statues:** 10,000–25,000 triangles.
- **Very large one-off models (bosses, landmarks):** up to about 40,000 triangles, in a scene where few are visible
  at once.
- Spend triangles where players look. Use a finer `voxel_px` and higher `texel_density` for faces and hands, a
  coarser grid for backs and bases, and set `coarsen: false` on parts that must stay sharp.
- Cards and rings are cheap: a card costs 4 triangles, and a 32-segment ring costs 256.

## Compatibility

- **ModelEngine R4.1.0:** tested in game. Zero-thickness one-face elements, dropped `null` faces, 22.5 degree
  element rotations and 2048 px textures all work. A model with about 18,600 elements and 46 bones ran in game
  without problems. The bundled example also imports cleanly. ModelEngine keeps textures in one shared
  namespace, and the texture names come from the output file name (`model.bbmodel` gives `model_main.png` and
  `model_detail.png`). Give every model a unique output file name.
- **Blockbench:** the output uses the 4.10 "free" model format (`box_uv: false`).
- **Blender:** tested with 5.3.1.

## Limitations

- **Hierarchy:** one object is one bone. Armatures and skinned meshes are not read. Animations are not exported
  (`animations` is empty); add them in Blockbench.
- **Curved surfaces:** voxel bones still step on curves. Use a finer `voxel_px` where it matters.
- **Slanted slabs:** only slabs that fit a single-axis rotation by a multiple of 22.5 degrees are converted.
  Compound slopes (for example 45 degrees about two axes) stay voxels.
- **Rings:** bands must have a constant cross-section around the object's local Z axis.
- **Cards:** each card object has one dominant plane.
- **Bone size:** Minecraft limits the size of a single item model, so keep each bone within about 48 px of its pivot.
  The report lists every bone's reach, and warns above `bone_extent_warn_px`.
- **Texture size:** faces never share texels, so the atlas grows with surface area. Very large models may need two
  atlases or a lower `texel_density`.
- **Speed:** baking runs on the CPU, and the per-texel ray loop runs in Python.
- **Static culling:** it assumes static bones never move. Animating one shows holes where its neighbours were
  culled.
- **Emissive:** this setting only changes how the texture is baked; it does not make anything glow in game.

## Example images

| | |
| --- | --- |
| ![Bust close-up](docs/example_bust.png) | ![Ring and cards](docs/example_ring_cards.png) |
| **Bust:** 0.5 px voxels with a two-scale cavity bake | **Ring:** 32 analytic segments on two bones; **studs:** emissive boxes; **leaves:** alpha cards |

![Tight budget](docs/example_tight_budget.png)

*The same scene converted with `--triangle-budget 1400`. The budget loop coarsens the twig, then the column, then
the bust, and lands at about 1,180 triangles.*

## License

MIT; see [LICENSE](LICENSE).
