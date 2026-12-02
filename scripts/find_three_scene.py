# scripts/find_three_scene.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

# Let's see what Graph.scene() returns or what Graph exposes
# We know Graph.scene() returns t.renderObjs.scene()
# Does t.renderObjs expose anything else?
pos = txt.find("t.renderObjs.scene()")
print(txt[pos-50:pos+150])
