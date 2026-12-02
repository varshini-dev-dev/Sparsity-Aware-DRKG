# scripts/find_three_objects3.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

idx = txt.find("var _d=")
end = txt.find("t.nodeThreeObject", idx)
keys_sub = txt[idx:end]
import re
print("All properties in _d:")
for prop in re.findall(r'([A-Za-z0-9_]+):', keys_sub):
    print(prop, end=", ")
print()
