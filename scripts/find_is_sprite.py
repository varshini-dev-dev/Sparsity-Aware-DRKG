# scripts/find_is_sprite.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

import re
pos = txt.find("isSprite")
print(txt[pos-80:pos+120])
pos2 = txt.find("SpriteMaterial")
print(txt[pos2-80:pos2+120])
