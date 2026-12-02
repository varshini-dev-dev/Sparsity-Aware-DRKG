# scripts/find_three_objects2.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

idx = txt.find("var _d=")
# find end of _d statement
end = txt.find(";", idx)
print(txt[idx:end])
