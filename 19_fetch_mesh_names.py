"""
19_fetch_mesh_names.py - Fetch English disease names from MESH IDs using NIH NLM API

Uses the official NIH NLM Linked Data API at https://id.nlm.nih.gov
to map the 532 transductive disease MESH IDs from the DRKG checkpoint
to their human-readable English names.

API endpoint: https://id.nlm.nih.gov/mesh/{mesh_id}.json
Rate limit: 0.1 seconds between requests
Output: mesh_to_name.json dictionary mapping disease_str -> English name
"""

import json
import re
import time
import torch
import requests

#  -----------------------------------------------------------
#  1. Load disease keys from DRKG checkpoint
#  -----------------------------------------------------------
print("Loading disease keys from DRKG checkpoint...")
maps = torch.load('checkpoints/splits_and_mappings.pt', weights_only=False)
disease_to_group = maps['disease_to_group']  # dict: disease_str -> 'LOW'|'MEDIUM'|'HIGH'

# Get all disease strings (keys of the dict)
all_disease_strings = list(disease_to_group.keys())
print(f"Found {len(all_disease_strings)} disease entity strings in checkpoint")

#  -----------------------------------------------------------
#  2. Extract MESH ID from disease string
#  -----------------------------------------------------------
def extract_mesh_id(disease_str):
    """
    Extract the MESH ID from a disease string.
    Input:  'Disease::MESH:D011538'
    Output: 'D011538' (just the ID part after 'MESH:')
    """
    s = disease_str.replace('Disease::', '')  # -> 'MESH:D011538'
    m = re.search(r'MESH:(\S+)', s)
    if m:
        return m.group(1)  # returns 'D011538'
    return None

# Build list of (disease_str, mesh_id) pairs
disease_mesh_pairs = []
for ds in all_disease_strings:
    mesh_id = extract_mesh_id(ds)
    if mesh_id:
        disease_mesh_pairs.append((ds, mesh_id))
    else:
        print(f"WARNING: Could not extract MESH ID from: {ds}")

print(f"Extracted MESH IDs for {len(disease_mesh_pairs)} disease strings")

#  -----------------------------------------------------------
#  3. NIH NLM API fetching function
#  -----------------------------------------------------------
def fetch_mesh_name(mesh_id):
    """
    Fetch disease name from NIH NLM Linked Data API.
    API: https://id.nlm.nih.gov/mesh/{mesh_id}.json
    Returns: English disease name str, or None if not found
    """
    url = f"https://id.nlm.nih.gov/mesh/{mesh_id}.json"

    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            if 'label' in data and '@value' in data['label']:
                name = data['label']['@value']
                return name.strip()
            else:
                return None
        else:
            return None
    except requests.exceptions.Timeout:
        return None
    except requests.exceptions.RequestException:
        return None
    except (KeyError, AttributeError):
        return None

#  -----------------------------------------------------------
#  4. Main fetching loop with rate limiting
#  -----------------------------------------------------------
print("\nStarting NIH NLM API fetch loop (with 0.1s rate limit)...")
mesh_to_name = {}  # dict mapping disease_str -> English name
found = 0
skipped = 0

for i, (disease_str, mesh_id) in enumerate(disease_mesh_pairs, 1):
    # Fetch name from NIH API
    name = fetch_mesh_name(mesh_id)

    if name:
        mesh_to_name[disease_str] = name
        found += 1
    else:
        skipped += 1

    # Rate limit: 0.1 seconds between requests to NIH API
    if i < len(disease_mesh_pairs):
        time.sleep(0.1)

#  -----------------------------------------------------------
#  4. Save dictionary to mesh_to_name.json
#  -----------------------------------------------------------
output_path = "mesh_to_name.json"
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(mesh_to_name, f, ensure_ascii=False, indent=2)

print(f"\n✅ Saved {found} mappings to {output_path}")
print(f"⏭️  Skipped {skipped} IDs where name could not be fetched")
print(f"📊 Coverage: {found/len(disease_mesh_pairs)*100:.1f}%")

#  -----------------------------------------------------------
#  5. Quick verification print (first 10 mappings)
#  -----------------------------------------------------------
print("\nFirst 10 mappings:")
for i, (disease_str, name) in enumerate(sorted(mesh_to_name.items())[:10]):
    # Print safely, handling any special characters
    safe_name = name.replace('\n', ' ').replace('\r', ' ') if name else 'None'
    print(f"  {disease_str} -> '{safe_name}'")

print(f"\nTotal: {found}/{len(disease_mesh_pairs)} disease names fetched from NIH NLM API")