# scripts/patch_three_export.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

target = "var _d=window.THREE?window.THREE:{"
replacement = "var _d=window.THREE=(window.THREE||{"

if target in txt:
    txt = txt.replace(target, replacement, 1)
    with open("assets/3d-force-graph.min.js", "w", encoding="utf-8") as f:
        f.write(txt)
    print("Successfully patched assets/3d-force-graph.min.js to expose window.THREE!")
else:
    print("Target pattern not found. Let's check:")
    idx = txt.find("var _d=")
    print(txt[idx:idx+50])
