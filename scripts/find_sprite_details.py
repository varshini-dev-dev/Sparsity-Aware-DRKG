# scripts/find_sprite_details.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

import re
m1 = re.search(r'class\s+([A-Za-z0-9_$]+)[^{]*\{\s*constructor[^}]*this\.isSprite\s*=\s*!0', txt)
m2 = re.search(r'class\s+([A-Za-z0-9_$]+)[^{]*\{\s*constructor[^}]*this\.isSpriteMaterial\s*=\s*!0', txt)
if not m2:
    m2 = re.search(r'this\.type="SpriteMaterial"', txt)
    if m2:
        print("Found SpriteMaterial type pos:", m2.start())
        print(txt[m2.start()-100:m2.start()+150])

print("Sprite class:", m1.group(1) if m1 else "not found")
