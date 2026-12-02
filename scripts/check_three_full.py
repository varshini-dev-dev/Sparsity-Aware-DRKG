# scripts/check_three_full.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

# Let's see if SpriteText or three-spritetext exists on CDN or npm
# But user said: "offline WebGL rendering" and "assets/3d-force-graph.min.js bundled locally".
# In 3D force graph, how does three-spritetext work?
# SpriteText is an npm package: https://unpkg.com/three-spritetext
# Let's check if PlaneGeometry / MeshBasicMaterial is in THREE
pos = txt.find("PlaneGeometry")
print("PlaneGeometry pos:", pos)
if pos != -1:
    print(txt[pos-30:pos+100])
