# scripts/check_three_exports.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

import re
# Find all classes exported or defined
print("Has THREE global?", "window.THREE=" in txt)
# Check what Three.js version was bundled or if THREE is in global scope
pos = txt.find("THREE =")
if pos != -1:
    print(txt[pos-50:pos+100])
else:
    print("THREE = not found")
