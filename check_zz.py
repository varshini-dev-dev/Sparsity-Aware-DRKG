import torch
emb = torch.load('checkpoints/zero_shot_embeddings.pt', weights_only=False)
print('zero_shot_embeddings keys:', list(emb.keys()))
if 'embeddings' in emb:
    e = emb['embeddings']
    print(f'embeddings shape: {e.shape}')
    print(f'type: {type(e)}')