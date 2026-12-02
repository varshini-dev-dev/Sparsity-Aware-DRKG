import torch
maps = torch.load('checkpoints/splits_and_mappings.pt', weights_only=False)
print('Keys:', list(maps.keys()))
for k in ['entity2id', 'relation2id', 'id2entity', 'id2relation']:
    if k in maps:
        val = maps[k]
        print(f"{k}: type={type(val)}, len={len(val) if hasattr(val, '__len__') else 'N/A'}")
        if isinstance(val, dict):
            items = list(val.items())[:3]
            for kk, vv in items:
                print(f"  {kk} -> {vv}")