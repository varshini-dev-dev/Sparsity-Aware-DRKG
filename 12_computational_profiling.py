"""
12_computational_profiling.py
Generates computational cost metrics (checkpoint size and parameter counts) 
from saved state dictionaries for the Review-II demo.
"""

import os
import torch
from pathlib import Path

def get_file_size_mb(filepath):
    if not filepath.exists():
        return "N/A"
    return f"{os.path.getsize(filepath) / (1024 * 1024):.2f} MB"

def get_param_count(filepath):
    if not filepath.exists():
        return "N/A"
        
    # Load the checkpoint
    ckpt = torch.load(filepath, map_location="cpu", weights_only=False)
    
    # Intelligently unpack the state dictionary
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt  # Assume it's already the raw state dict
        
    # Count only the floating-point tensors (the actual learned parameters)
    total_params = 0
    if isinstance(state_dict, dict):
        for key, tensor in state_dict.items():
            if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
                total_params += tensor.numel()
                
    return f"{total_params:,}"

def main():
    BASE_DIR = Path(__file__).resolve().parent
    CKPT_DIR = BASE_DIR / "checkpoints"
    
    vanilla_ckpt = CKPT_DIR / "vanilla_rgcn.pt"
    proposed_ckpt = CKPT_DIR / "optimized_sparsity.pt"
    
    print("\n=======================================================")
    print(" STEP 13: COMPUTATIONAL PROFILING (REVIEW-II DEMO)")
    print("=======================================================")
    print(f"{'Model':<25} | {'Parameters':<15} | {'Checkpoint Size'}")
    print("-" * 65)
    
    v_params = get_param_count(vanilla_ckpt)
    v_size = get_file_size_mb(vanilla_ckpt)
    print(f"{'Vanilla R-GCN':<25} | {v_params:<15} | {v_size}")
    
    p_params = get_param_count(proposed_ckpt)
    p_size = get_file_size_mb(proposed_ckpt)
    print(f"{'Sparsity-Aware R-GCN':<25} | {p_params:<15} | {p_size}")
    
    print("-" * 65)
    print("\n* Note: Memory exhaustion occurred during ComplEx baseline training,")
    print("  highlighting the strict hardware constraints of the 5.87M triple graph.")
    print("=======================================================\n")

if __name__ == "__main__":
    main()