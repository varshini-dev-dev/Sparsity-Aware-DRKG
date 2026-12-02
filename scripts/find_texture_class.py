# scripts/find_texture_class.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

import re
# Texture class
m = re.search(r'class\s+([A-Za-z0-9_$]+)[^{]*\{\s*constructor[^}]*this\.isTexture\s*=\s*!0', txt)
if m:
    print("Texture class:", m.group(1))
# CanvasTexture class if any
for m in re.finditer(r'isCanvasTexture', txt):
    print("Found CanvasTexture")
