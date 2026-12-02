# scripts/check_three_export_opportunity.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

# Let's see how _d is created
pos = txt.find("var _d=")
print(txt[pos:pos+120])
