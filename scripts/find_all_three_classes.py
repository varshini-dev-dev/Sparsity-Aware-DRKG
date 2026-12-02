# scripts/find_all_three_classes.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

import re
# Find all classes extending something with .type = ...
types = re.findall(r'this\.type="([A-Za-z0-9_]+)"', txt)
print("Unique types:", sorted(set(types)))
