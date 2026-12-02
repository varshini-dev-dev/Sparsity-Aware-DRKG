# scripts/find_three_renderer.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

# Let's see if SpriteText is bundled anywhere
print("three-spritetext" in txt)
print("SpriteText" in txt)
# Check where _d is
print("_d in bundle:", txt.count("var _d="))
