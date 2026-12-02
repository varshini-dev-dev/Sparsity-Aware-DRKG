import torch
model = torch.load('checkpoints/final_hybrid_model.pt', weights_only=False)
sd = model['state_dict']
print('State dict keys (first 30):')
keys = list(sd.keys())
for k in keys[:30]:
    v = sd[k]
    print(f"  {k}: shape={v.shape}")