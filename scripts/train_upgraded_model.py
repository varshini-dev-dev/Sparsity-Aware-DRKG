"""
scripts/train_upgraded_model.py

Trains and evaluates upgraded models for DRKG drug repurposing:
  Variant 2: + Hard negative sampling & margin ranking loss (ablation)
  Variant 3: + Multimodal gating, relation-aware alignment, multi-hop context (full upgrade)

Usage:
  python scripts/train_upgraded_model.py --variant all --epochs 15
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Ensure root directory is on python path
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from kg_common import (CKPT_DIR, RESULTS_DIR, section, require_checkpoints,
                       load_splits, evaluate_stratified, print_results_table, set_seed)
from models.upgraded_repurposing_model import UpgradedRepurposingModel


SEED = 42
DIM = 64
NUM_BASES = 30
LR = 0.0005
WEIGHT_DECAY = 1e-5
EVAL_EVERY = 5
PATIENCE = 6


def build_sparsity_features(ckpt):
    """Compute 2-D sparsity features [log(1+deg), 1/(1+deg)] on GNN subgraph."""
    edge_index = ckpt["gnn_edge_index"]
    n_nodes = ckpt["n_nodes"]
    deg = torch.zeros(n_nodes, dtype=torch.float32)
    deg.index_add_(0, edge_index[0], torch.ones(len(edge_index[0]), dtype=torch.float32))
    deg.index_add_(0, edge_index[1], torch.ones(len(edge_index[0]), dtype=torch.float32))
    return torch.cat([torch.log1p(deg).unsqueeze(1),
                      (1.0 / (1.0 + deg)).unsqueeze(1)], dim=1)


class FastHardNegativeSampler:
    """
    Precomputes indexed hard negative pools for all training diseases:
    - 4 semantically hard negatives (drugs treating similar diseases)
    - 4 high-degree hub negatives
    - 4 random candidate negatives
    All guaranteed disjoint from known treatments for the disease.
    """
    def __init__(self, ckpt, text_nodes, n_sem=4, n_hub=4, n_rand=4):
        self.total_negs = n_sem + n_hub + n_rand
        candidates = ckpt["compound_candidate_ids"]
        known_true = ckpt["known_true_pairs"]
        train_triples = ckpt["train_triples"]

        # Map disease -> training drugs
        disease_to_drugs = {}
        for c, d in train_triples.tolist():
            disease_to_drugs.setdefault(d, set()).add(c)

        # Top hub drugs
        edge_index = ckpt["edge_index"]
        all_degrees = torch.bincount(edge_index[0], minlength=ckpt["n_nodes"]) + \
                      torch.bincount(edge_index[1], minlength=ckpt["n_nodes"])
        cand_degrees = all_degrees[candidates]
        _, hub_indices = torch.topk(cand_degrees, k=min(100, len(candidates)))
        hub_drugs = candidates[hub_indices].tolist()

        # Semantic similarities between disease text representations
        train_d_nodes = sorted(list(disease_to_drugs.keys()))
        d_embs = F.normalize(text_nodes[train_d_nodes], p=2, dim=1)
        sim_matrix = torch.mm(d_embs, d_embs.t())

        # Precompute per-disease pools
        self.disease_pools = {}
        for i, d_node in enumerate(train_d_nodes):
            chosen = []

            # 1. Semantically similar drugs
            sim_scores = sim_matrix[i]
            _, top_sim_idx = torch.topk(sim_scores, k=min(15, len(train_d_nodes)))
            for s_idx in top_sim_idx.tolist():
                other_d = train_d_nodes[s_idx]
                if other_d != d_node:
                    for drug in disease_to_drugs.get(other_d, []):
                        if (drug, d_node) not in known_true and drug not in chosen:
                            chosen.append(drug)
                            if len(chosen) >= n_sem:
                                break
                if len(chosen) >= n_sem:
                    break

            # 2. Hub drugs
            for h in hub_drugs:
                if len(chosen) >= (n_sem + n_hub):
                    break
                if (h, d_node) not in known_true and h not in chosen:
                    chosen.append(h)

            # 3. Random negatives
            rand_perm = torch.randperm(len(candidates)).tolist()
            for r_idx in rand_perm:
                if len(chosen) >= self.total_negs:
                    break
                c_rand = int(candidates[r_idx].item())
                if (c_rand, d_node) not in known_true and c_rand not in chosen:
                    chosen.append(c_rand)

            self.disease_pools[d_node] = torch.tensor(chosen[:self.total_negs], dtype=torch.long)

    def sample(self, train_triples):
        """Vectorized gather of negative tensor [B, total_negs]."""
        d_nodes = train_triples[:, 1].tolist()
        return torch.stack([self.disease_pools[d] for d in d_nodes])


def train_model(variant="full_upgrade", max_epochs=15, seed=42):
    """Train upgraded model or ablation variant."""
    section(f"TRAINING PIPELINE: {variant.upper()} (Seed={seed}, Epochs={max_epochs})")
    set_seed(seed)
    ckpt = load_splits()

    zs = torch.load(CKPT_DIR / "zero_shot_embeddings.pt", weights_only=False)
    text_all = zs["embeddings"].float()
    global_ids = ckpt["node_entities"]
    text_nodes = text_all[global_ids].contiguous()
    del text_all
    text_nodes.requires_grad_(False)

    sparse_feats = build_sparsity_features(ckpt)
    n_nodes = ckpt["n_nodes"]
    n_rel = ckpt["n_subrel"]
    treats_rel = ckpt["treats_local_rel"]
    edge_index = ckpt["gnn_edge_index"]
    edge_type = ckpt["gnn_edge_type"]
    train_triples = ckpt["train_triples"]
    val_triples = ckpt["val_triples"]
    candidates = ckpt["compound_candidate_ids"]
    known_true = ckpt["known_true_pairs"]
    disease_degree = ckpt["disease_node_degree"]

    use_multimodal_gate = (variant == "full_upgrade")

    model = UpgradedRepurposingModel(
        n_nodes=n_nodes,
        n_rels=n_rel,
        dim=DIM,
        num_bases=NUM_BASES,
        treats_rel=treats_rel,
        text_emb=text_nodes,
        sparse_feats=sparse_feats,
        use_multimodal_gate=use_multimodal_gate
    )

    # Initialize weights from baseline checkpoint final_hybrid_model.pt
    base_ckpt_path = CKPT_DIR / "final_hybrid_model.pt"
    if base_ckpt_path.exists():
        print(f"[*] Initializing weights from {base_ckpt_path.name}...")
        base_ckpt = torch.load(base_ckpt_path, weights_only=False)
        base_sd = base_ckpt["state_dict"]
        loaded = 0
        for k, v in base_sd.items():
            if k in model.state_dict() and model.state_dict()[k].shape == v.shape:
                model.state_dict()[k].copy_(v)
                loaded += 1
        print(f"    Loaded {loaded} baseline weight tensors successfully.")

    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=LR, weight_decay=WEIGHT_DECAY
    )

    sampler = FastHardNegativeSampler(ckpt, text_nodes, n_sem=4, n_hub=4, n_rand=4)

    pos_c = train_triples[:, 0]
    pos_d = train_triples[:, 1]

    # Inverse degree weighting for low-tier balancing
    w_pos = torch.tensor(
        [1.0 / math.log(disease_degree.get(int(d), 1) + 2) for d in pos_d],
        dtype=torch.float32
    )
    w_pos = w_pos / w_pos.mean()

    # Pre-allocate scoring function for validation
    eval_state = [None]
    def score_fn(cand_ids, disease_id):
        z, f_c = eval_state[0]
        hd = model.decoder.disease_branch(z[disease_id])
        return (f_c[cand_ids] * hd).sum(dim=1)

    # Initial baseline evaluation before training
    model.eval()
    with torch.no_grad():
        z_init = model.encode(edge_index, edge_type)
        f_c_init = model.decoder.compound_branch(z_init)
        eval_state[0] = (z_init, f_c_init)
    df_init, _ = evaluate_stratified(
        score_fn, val_triples, ckpt["disease_node_to_group"],
        candidates, known_true, verbose=False
    )
    init_val_mrr = float(df_init.loc["OVERALL", "MRR"])
    print(f"[*] Initial Val MRR before fine-tuning: {init_val_mrr:.4f} "
          f"(LOW: {df_init.loc['LOW', 'MRR']:.4f}, MED: {df_init.loc['MEDIUM', 'MRR']:.4f}, HIGH: {df_init.loc['HIGH', 'MRR']:.4f})")

    best_val_mrr = init_val_mrr
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    bad_evals = 0

    if variant == "full_upgrade":
        save_path = CKPT_DIR / "upgraded_hybrid_model.pt"
    else:
        save_path = CKPT_DIR / "ablation_rank_loss.pt"

    t_start = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        z = model.encode(edge_index, edge_type)

        # Fast vectorized hard negative sampling
        neg_c = sampler.sample(train_triples)  # (B, K)

        # Scores for positives
        s_pos = model.score_pairs(z, pos_c, pos_d)  # (B,)

        # Scores for negatives
        B, K = neg_c.shape
        neg_d_expanded = pos_d.unsqueeze(1).expand(-1, K).reshape(-1)
        s_negs_flat = model.score_pairs(z, neg_c.reshape(-1), neg_d_expanded)
        s_negs = s_negs_flat.reshape(B, K)

        # Combined Loss: BCE with hard negatives + Margin Ranking Loss
        loss_bce_pos = 10.0 * (w_pos * F.binary_cross_entropy_with_logits(s_pos, torch.ones_like(s_pos), reduction='none')).mean()
        loss_bce_neg = (w_pos.unsqueeze(1) * F.binary_cross_entropy_with_logits(s_negs, torch.zeros_like(s_negs), reduction='none')).mean()
        diff = s_pos.unsqueeze(1) - s_negs
        loss_margin = (w_pos.unsqueeze(1) * F.relu(1.0 - diff)).mean()

        loss = loss_bce_pos + loss_bce_neg + 0.5 * loss_margin

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        print(f"Epoch {epoch:>2}/{max_epochs} | Loss: {loss.item():.4f} | Elapsed: {time.time() - t_start:.1f}s", flush=True)

        # Evaluation every EVAL_EVERY epochs
        if epoch % EVAL_EVERY == 0 or epoch == max_epochs:
            model.eval()
            with torch.no_grad():
                z_eval = model.encode(edge_index, edge_type)
                f_c = model.decoder.compound_branch(z_eval)
                eval_state[0] = (z_eval, f_c)

            df_val, _ = evaluate_stratified(
                score_fn, val_triples, ckpt["disease_node_to_group"],
                candidates, known_true, verbose=False
            )
            val_mrr = float(df_val.loc["OVERALL", "MRR"])
            low_mrr = float(df_val.loc["LOW", "MRR"])
            med_mrr = float(df_val.loc["MEDIUM", "MRR"])
            high_mrr = float(df_val.loc["HIGH", "MRR"])

            print(f"  --> [Val Epoch {epoch:>2}] OVERALL MRR: {val_mrr:.4f} "
                  f"| LOW: {low_mrr:.4f} | MED: {med_mrr:.4f} | HIGH: {high_mrr:.4f}", flush=True)

            if val_mrr >= best_val_mrr:
                best_val_mrr = val_mrr
                bad_evals = 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                torch.save({
                    "state_dict": best_state,
                    "config": {
                        "dim": DIM,
                        "num_bases": NUM_BASES,
                        "variant": variant,
                        "use_multimodal_gate": use_multimodal_gate,
                        "best_epoch": epoch,
                        "best_val_mrr": best_val_mrr,
                    },
                    "best_val_mrr": best_val_mrr
                }, save_path)
                print(f"      [*] Best validation checkpoint saved ({save_path.name})", flush=True)
            else:
                bad_evals += 1
                if bad_evals >= PATIENCE:
                    print(f"Early stopping at epoch {epoch}.", flush=True)
                    break

    # Save final best checkpoint
    torch.save({
        "state_dict": best_state,
        "config": {
            "dim": DIM,
            "num_bases": NUM_BASES,
            "variant": variant,
            "use_multimodal_gate": use_multimodal_gate,
            "best_val_mrr": best_val_mrr,
        },
        "best_val_mrr": best_val_mrr
    }, save_path)

    # Evaluate best weights on test set
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        z_eval = model.encode(edge_index, edge_type)
        f_c = model.decoder.compound_branch(z_eval)
        eval_state[0] = (z_eval, f_c)

    df_test, records = evaluate_stratified(
        score_fn, ckpt["test_triples"], ckpt["disease_node_to_group"],
        candidates, known_true, verbose=False
    )
    print_results_table(f"FINAL TEST RESULTS: {variant.upper()}", df_test)

    return df_test, records, save_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["rank_loss_only", "full_upgrade", "all"],
                        default="all", help="Model variant to train")
    parser.add_argument("--epochs", type=int, default=12, help="Training epochs")
    args = parser.parse_args()

    require_checkpoints([
        CKPT_DIR / "splits_and_mappings.pt",
        CKPT_DIR / "zero_shot_embeddings.pt",
        CKPT_DIR / "final_hybrid_model.pt"
    ])

    if args.variant in ["rank_loss_only", "all"]:
        train_model("rank_loss_only", max_epochs=args.epochs)

    if args.variant in ["full_upgrade", "all"]:
        train_model("full_upgrade", max_epochs=args.epochs)


if __name__ == "__main__":
    main()
