import torch
model = torch.load('checkpoints/final_hybrid_model.pt', weights_only=False)
print('Model type:', type(model).__name__)
print('Model keys (top-level):', list(model.keys())[:20] if isinstance(model, dict) else 'N/A')
if isinstance(model, dict):
    for k in list(model.keys())[:20]:
        v = model[k]
        print(f"  {k}: type={type(v).__name__}, shape/len={str(v.shape)[:50] if hasattr(v, 'shape') else len(v)[:50]}")
else:
    print("Model attributes:")
    for k, v in vars(model).items():
        print(f"  {k}: {type(v).__name__}")