# scripts/verify_all.py
import sys
import os
from pathlib import Path
import py_compile
import json
import importlib.util

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

print("1. Compiling 18_master_dashboard.py...")
py_compile.compile(str(ROOT_DIR / "18_master_dashboard.py"), doraise=True)
print("   -> 18_master_dashboard.py compiled cleanly with zero syntax errors!")

print("2. Compiling scripts/build_entity_cache.py...")
py_compile.compile(str(ROOT_DIR / "scripts" / "build_entity_cache.py"), doraise=True)
print("   -> scripts/build_entity_cache.py compiled cleanly!")

print("3. Checking checkpoints/entity_names_cache.json mappings...")
with open(str(ROOT_DIR / "checkpoints" / "entity_names_cache.json"), "r", encoding="utf-8") as f:
    cache = json.load(f)

names = cache.get("names", {})
test_keys = {
    "DB09140": "Oxygen",
    "Compound::DB09140": "Oxygen",
    "DB09330": "Osimertinib",
    "Compound::DB09330": "Osimertinib"
}

for k, expected in test_keys.items():
    val = names.get(k)
    assert val == expected, f"Expected {k} -> {expected}, got {val}"
    print(f"   -> {k} correctly resolves to '{val}' in cache")

print("4. Testing clean_entity_name function from 18_master_dashboard...")
spec = importlib.util.spec_from_file_location("dashboard_mod", str(ROOT_DIR / "18_master_dashboard.py"))
dashboard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dashboard)

res1 = dashboard.clean_entity_name("DB09140")
res2 = dashboard.clean_entity_name("Compound::DB09140")
res3 = dashboard.clean_entity_name("DB09330")
res4 = dashboard.clean_entity_name("Compound::DB09330")

print(f"   -> clean_entity_name('DB09140') = '{res1}'")
print(f"   -> clean_entity_name('Compound::DB09140') = '{res2}'")
print(f"   -> clean_entity_name('DB09330') = '{res3}'")
print(f"   -> clean_entity_name('Compound::DB09330') = '{res4}'")

assert "Oxygen" in res1, f"Expected Oxygen in {res1}"
assert "Oxygen" in res2, f"Expected Oxygen in {res2}"
assert "Osimertinib" in res3, f"Expected Osimertinib in {res3}"
assert "Osimertinib" in res4, f"Expected Osimertinib in {res4}"

print("\nALL VERIFICATIONS PASSED SUCCESSFULLY!")
