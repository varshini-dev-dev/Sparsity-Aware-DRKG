# scripts/find_classes_vars.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

import re
# For PlaneGeometry, MeshBasicMaterial, Line, LineBasicMaterial, EllipseCurve, ArcCurve, Group, Mesh
targets = ['PlaneGeometry', 'MeshBasicMaterial', 'LineBasicMaterial', 'BufferGeometry', 'Group', 'Mesh', 'Line']
for t in targets:
    m = re.search(r'let\s+([A-Za-z0-9_$]+)\s*=\s*class[^{]*\{\s*constructor[^}]*this\.type="' + t + r'"', txt)
    if not m:
        m = re.search(r'class\s+([A-Za-z0-9_$]+)[^{]*\{\s*constructor[^}]*this\.type="' + t + r'"', txt)
    if not m:
        m = re.search(r'function\s+([A-Za-z0-9_$]+)[^{]*\{\s*[^}]*this\.type="' + t + r'"', txt)
    print(t, "->", m.group(1) if m else "not found")
