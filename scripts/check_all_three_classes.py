# scripts/check_all_three_classes.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

import re
# Find all occurrences of window.THREE
for m in re.finditer(r"window\.THREE\?window\.THREE:\{([^}]+)\}", txt):
    sub = m.group(1)
    classes = [c.split(":")[0].strip() for c in sub.split(",") if ":" in c]
    print("Exported:", [c for c in classes if c and c[0].isupper()])
