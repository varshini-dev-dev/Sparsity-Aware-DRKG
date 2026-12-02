import torch
maps = torch.load('checkpoints/splits_and_mappings.pt', weights_only=False)
for k in ['disease_to_group', 'disease_node_to_group', 'cohort_diseases']:
    if k in maps:
        val = maps[k]
        print(f"{k}: type={type(val)}, len={len(val) if hasattr(val, '__len__') else 'N/A'}")
        # print first few items
        if hasattr(val, '__iter__'):
            items = list(val.items())[:5] if isinstance(val, dict) else list(val)[:5]
            for it in items:
                print(f"  {it}")