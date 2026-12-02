# scripts/find_sprite_class.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

import re
print("isSprite:", "isSprite" in txt)
print("SpriteMaterial:", "SpriteMaterial" in txt)
