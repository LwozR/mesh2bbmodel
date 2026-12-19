"""mesh2bbmodel: convert high-detail Blender meshes into ModelEngine / Blockbench `.bbmodel` files.

Run inside Blender (headless):

    blender -b scene.blend -P mesh2bbmodel/convert.py -- --config config.json --out model.bbmodel
"""

__version__ = "1.0.0"
