# scripts/inspect_three.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

import re
matches = re.findall(r"window\.THREE\?window\.THREE:\{([^}]+)\}", txt)
for i, m in enumerate(matches):
    print(f"Match {i}:")
    keys = [k.split(":")[0].strip() for k in m.split(",") if ":" in k]
    print(keys)
