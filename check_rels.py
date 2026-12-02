import torch
maps = torch.load('checkpoints/splits_and_mappings.pt', weights_only=False)
rel2id = maps['relation2id']
id2rel = maps['id2relation']
# Find 'treats' and gene/protein related relations
for k, v in sorted(rel2id.items()):
    if 'treats' in k or 'Gene' in k or 'Protein' in k or 'Compound' in k:
        print(f"{k} -> {v}")