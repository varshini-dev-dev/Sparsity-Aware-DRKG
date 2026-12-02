# scripts/test_window_three.py
# Simulate executing 3d-force-graph.min.js in a JS environment or verify the JS syntax
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

pos = txt.find("var _d=window.THREE=")
print("Found patch at position:", pos)
print(txt[pos:pos+70])
# Check if parentheses balance
sub = txt[pos:pos+300]
print("Slice:", sub[:150])
