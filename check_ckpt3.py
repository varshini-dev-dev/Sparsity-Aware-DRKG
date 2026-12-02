import torch
model = torch.load('checkpoints/final_hybrid_model.pt', weights_only=False)
print('Model type:', type(model).__name__)
print('Model keys:')
for k in model.keys():
    v = model[k]
    print(f"  {k}: type={type(v).__name__}")
    if k == 'config':
        print(f"    config value: {v}")
    elif hasattr(v, 'shape'):
        print(f"    shape: {v.shape}")
    elif hasattr(v, '__len__'):
        print(f"    len: {len(v)}")