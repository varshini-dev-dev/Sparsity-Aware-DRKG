import requests
# Try different formats
tests = [
    'https://mydisease.info/v1/query?q=mondo.xrefs.mesh:D011538',
    'https://mydisease.info/v1/query?q=D011538',
    'https://mydisease.info/v1/query?q=mondo.xrefs.MESH:D011538',
]
for url in tests:
    try:
        r = requests.get(url, timeout=5)
        j = r.json()
        print(f'{url} => {r.status_code}: total={j.get("total", "N/A")}, hits={len(j.get("hits", []))}')
    except Exception as e:
        print(f'{url} => Error: {e}')
