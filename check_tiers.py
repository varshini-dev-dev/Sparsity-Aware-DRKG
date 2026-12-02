import torch
maps = torch.load('checkpoints/splits_and_mappings.pt', weights_only=False)
disease_to_group = maps['disease_to_group']
# group by tier
tiers = {}
for disease_str, tier in disease_to_group.items():
    if tier not in tiers:
        tiers[tier] = []
    tiers[tier].append(disease_str)
for tier, diseases in tiers.items():
    print(f"{tier}: {len(diseases)} diseases")
    # show first 3
    for d in diseases[:3]:
        print(f"  {d}")