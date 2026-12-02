# scripts/create_ring.py
with open("assets/3d-force-graph.min.js", "r", encoding="utf-8") as f:
    txt = f.read()

# Let's check how LineLoop or Line works with BufferGeometry and Vector3
pos = txt.find("var _d=window.THREE=")
end = txt.find("t.nodeThreeObject", pos)
print("Line in _d:", "Line:" in txt[pos:end])
print("LineBasicMaterial in _d:", "LineBasicMaterial:" in txt[pos:end])
print("BufferGeometry in _d:", "BufferGeometry:" in txt[pos:end])
print("BufferAttribute in _d:", "BufferAttribute:" in txt[pos:end])
print("Vector3 in _d:", "Vector3:" in txt[pos:end])
