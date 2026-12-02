"""
06_ablation.py — Stage 6: ablation study (D9).

Demonstrates the contribution of each sparsity-aware mechanism by training the
SAME model class / training routine as stage 05 (loaded from
05_sparsity_aware_rgcn.py via importlib — no reimplementation, no second
evaluation code path), each time switching exactly ONE mechanism off:

    (a) no MLP feature fusion   (raw frozen TransE input, no sparsity feats)
    (b) no inverse-degree attention weighting (plain relational GAT)
    (c) BCE loss instead of the self-adversarial margin loss
    (d) no per-triple loss reweighting

Run AFTER: 01, 02 (TransE features), 05 must exist (class definition).
Run BEFORE: 07_evaluation.py
"""

import importlib.util
from pathlib import Path

import torch

from kg_common import CKPT_DIR, section, require_checkpoints, load_splits, set_seed

SEED = 42

SPEC = importlib.util.spec_from_file_location(
    "stage05_model", Path(__file__).resolve().parent / "05_sparsity_aware_rgcn.py")
stage05 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage05)


def main():
    section("06: ABLATION STUDY — SETUP")
    require_checkpoints([CKPT_DIR / "splits_and_mappings.pt",
                         CKPT_DIR / "transe_model.pt"])
    set_seed(SEED)
    ckpt = load_splits()
    print("Using the SAME SparsityAwareGAT class and training routine as stage 05")
    print("(loaded from 05_sparsity_aware_rgcn.py via importlib).")
    print("Full model (all 4 mechanisms on) is trained by stage 05 itself.")

    configs = [
        # (checkpoint,              description,           flags)
        ("ablation_nofusion", "no MLP feature fusion",
         dict(use_feature_fusion=False)),
        ("ablation_nodegreeweight", "no inverse-degree attention weighting",
         dict(use_degree_weighting=False)),
        ("ablation_bce", "BCE loss instead of self-adversarial margin",
         dict(loss_type="bce")),
        ("ablation_noreweight", "no per-triple loss reweighting",
         dict(use_loss_reweighting=False)),
    ]
    for ckpt_name, desc, flags in configs:
        section(f"06: ABLATION — {desc} (flags: {flags})")
        model, best_state, best_val = stage05.train_sparsity_model(
            ckpt, name=desc, **flags)
        out = CKPT_DIR / f"{ckpt_name}.pt"
        torch.save({"state_dict": {k: v for k, v in model.state_dict().items()},
                    "config": {"dim": stage05.DIM, "heads": stage05.HEADS,
                               "lr": stage05.LR, "seed": SEED,
                               "use_feature_fusion": flags.get(
                                   "use_feature_fusion", True),
                               "use_degree_weighting": flags.get(
                                   "use_degree_weighting", True),
                               "use_loss_reweighting": flags.get(
                                   "use_loss_reweighting", True),
                               "loss_type": flags.get("loss_type",
                                                      "adv_margin"),
                               "best_epoch": best_state["epoch"]},
                    "best_val_mrr": best_val}, out)
        print(f"Saved: {out} (best epoch {best_state['epoch']}, "
              f"val MRR {best_val:.4f})")

    print("\nSTAGE 06 COMPLETE.")


if __name__ == "__main__":
    main()
