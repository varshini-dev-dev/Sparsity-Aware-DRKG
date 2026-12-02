# scripts/find_three_objects.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

# Let's see what is inside _d in the bundle
idx = txt.find("var _d=")
if idx != -1:
    print(txt[idx:idx+500])
