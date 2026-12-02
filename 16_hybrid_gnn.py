"""
16_hybrid_gnn.py — Stage 16: FINAL hybrid engine (semantic + topological).

Combines the zero-shot text embeddings from stage 15 with the sparsity-aware
graph topology of stage 11's optimized R-GCN:

    frozen text (97,238 x 384, all-MiniLM-L6-v2)   [stage 15, requires_grad=False]
        -> nn.Linear(384, 64) projector            (memory-safe compression)
        -> concat with 2-D sparsity features       [log(1+deg), 1/(1+deg)]
        -> MLP 66 -> 128 -> 64                     (feature fusion)
        -> 2 x GatedRGCNLayer (stage 11 structure: RGCNConv basis-decomposed,
           self-information gate with +1.0 bias init, num_bases=30)
        -> ASYMMETRIC NEURAL DECODER (NOT DistMult):
               score(c, d) = < f_c(z_c), g_d(z_d) >
               f_c, g_d = SEPARATE 2-layer MLPs (no shared weights — the
               (compound, disease) argument order matters, unlike DistMult's
               symmetric single-diagonal scoring). Dot output keeps evaluation
               memory-safe on CPU: the compound branch is precomputed once per
               encode, so scoring 24,313 candidates per disease is one matvec.

Training: inverse-degree weighted BCE (per-triple weight 1/log(treat_degree+2),
mean-normalized; positives weighted x10 against their 10 sampled negatives),
100 epochs, early-stopping patience 15 val evaluations (eval every 5) on
filtered MRR over ALL Compound:: candidates.

Memory safety (CPU): frozen text buffer 97,238 x 384 (~150 MB, no gradients);
per-iteration transients are the usual (E x dim) message tensors on the 666K
edge GNN graph; decoder precomputes the compound branch per encode.

Output: checkpoints/final_hybrid_model.pt

Run AFTER: 01_data_prep.py and 15_zero_shot_encoder.py
"""

import importlib.util
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from kg_common import (CKPT_DIR, section, require_checkpoints, load_splits,
                       evaluate_stratified, print_results_table, set_seed)

SEED = 42
TEXT_DIM = 384
DIM = 64
NUM_BASES = 30
LR = 0.01
WEIGHT_DECAY = 1e-5
POS_WEIGHT = 10
MAX_EPOCHS = 100
EVAL_EVERY = 5
PATIENCE = 15  # val evaluations without improvement

# stage 11 provides the reviewed R-GCN structure (GatedRGCNLayer with the
# +1.0 gate-bias init) — reused here, no reimplementation
_SPEC11 = importlib.util.spec_from_file_location(
    "stage11_model", Path(__file__).resolve().parent / "11_optimized_sparsity.py")
stage11 = importlib.util.module_from_spec(_SPEC11)
_SPEC11.loader.exec_module(stage11)


class AsymmetricNeuralDecoder(nn.Module):
    """score(c, d) = < f_c(z_c), g_d(z_d) > with SEPARATE nonlinear branches.

    Asymmetric: the compound side and the disease side have entirely different
    weights (DistMult would score with one shared diagonal vector). The dot
    output keeps evaluation cheap: f_c can be precomputed for all candidates.
    """

    def __init__(self, dim):
        super().__init__()
        self.comp = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.dis = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))

    def compound_branch(self, z_c):
        return self.comp(z_c)

    def forward(self, z_c, z_d):
        return (self.comp(z_c) * self.dis(z_d)).sum(dim=1)


class HybridGNN(nn.Module):
    """Text->graph hybrid: frozen semantics + sparsity features -> R-GCN."""

    def __init__(self, n_nodes, n_rels, dim, num_bases, treats_rel,
                 text_emb, sparse_feats):
        super().__init__()
        assert text_emb.shape == (n_nodes, TEXT_DIM)
        assert sparse_feats.shape == (n_nodes, 2)
        # 1) frozen semantic vectors — buffers never receive gradients
        text_emb = text_emb.detach().clone().requires_grad_(False)
        self.register_buffer("text_emb", text_emb)
        # 2) memory-safe projector 384 -> 64
        self.projector = nn.Linear(TEXT_DIM, dim)
        # 3) fusion: [projected text 64 || sparsity 2] -> 128 -> 64
        self.sparse_feats = sparse_feats.detach().clone()
        self.fusion = nn.Sequential(
            nn.Linear(dim + 2, 128), nn.ReLU(), nn.Linear(128, dim))
        # 4) stage-11 R-GCN message passing (gated, basis-decomposed)
        self.layer1 = stage11.GatedRGCNLayer(dim, n_rels, num_bases,
                                             use_self_gate=True)
        self.layer2 = stage11.GatedRGCNLayer(dim, n_rels, num_bases,
                                             use_self_gate=True)
        # 5) asymmetric neural decoder
        self.decoder = AsymmetricNeuralDecoder(dim)

    def input_features(self):
        return self.fusion(torch.cat(
            [self.projector(self.text_emb), self.sparse_feats], dim=1))

    def encode(self, edge_index, edge_type):
        x = self.input_features()
        x = F.relu(self.layer1(x, edge_index, edge_type))
        return self.layer2(x, edge_index, edge_type)

    def score_pairs(self, z, compound_ids, disease_ids):
        return self.decoder(z[compound_ids], z[disease_ids])


def build_sparsity_features(ckpt):
    """2-D structural sparsity features (same definition as stage 05):
    f1 = log(1 + degree), f2 = 1/(1 + degree) on the GNN training graph."""
    edge_index = ckpt["gnn_edge_index"]
    n_nodes = ckpt["n_nodes"]
    deg = torch.zeros(n_nodes, dtype=torch.float32)
    deg.index_add_(0, edge_index[0],
                   torch.ones(len(edge_index[0]), dtype=torch.float32))
    deg.index_add_(0, edge_index[1],
                   torch.ones(len(edge_index[0]), dtype=torch.float32))
    return torch.cat([torch.log1p(deg).unsqueeze(1),
                      (1.0 / (1.0 + deg)).unsqueeze(1)], dim=1)


def build_node_index_to_global(ckpt):
    """Map GNN node id -> global entity id (row into the frozen text table)."""
    return ckpt["node_entities"]  # LongTensor [n_nodes] of global entity ids


def main():
    section("16: HYBRID GNN — SETUP")
    require_checkpoints([CKPT_DIR / "splits_and_mappings.pt",
                         CKPT_DIR / "zero_shot_embeddings.pt"])
    set_seed(SEED)
    ckpt = load_splits()

    zs = torch.load(CKPT_DIR / "zero_shot_embeddings.pt", weights_only=False)
    text_all = zs["embeddings"].float()
    print(f"Zero-shot embeddings: {tuple(text_all.shape)} ({zs['model_name']}, "
          f"{text_all.numel() * 4 / 1e6:.0f} MB)")

    # align the frozen text table to the GNN node space via global entity ids
    global_ids = build_node_index_to_global(ckpt)
    text_nodes = text_all[global_ids].contiguous()   # [n_nodes, 384]
    del text_all
    text_nodes.requires_grad_(False)                 # frozen (1)
    print(f"Aligned to GNN node space: {tuple(text_nodes.shape)} "
          f"(requires_grad={text_nodes.requires_grad})")

    sparse_feats = build_sparsity_features(ckpt)
    n_nodes, n_rel = ckpt["n_nodes"], ckpt["n_subrel"]
    edge_index, edge_type = ckpt["gnn_edge_index"], ckpt["gnn_edge_type"]
    train_triples = ckpt["train_triples"]
    val_triples = ckpt["val_triples"]
    neg_compound_ids = ckpt["neg_compound_ids"]
    candidates = ckpt["compound_candidate_ids"]
    known_true_pairs = ckpt["known_true_pairs"]
    disease_degree = ckpt["disease_node_degree"]

    model = HybridGNN(n_nodes, n_rel, DIM, NUM_BASES,
                      ckpt["treats_local_rel"], text_nodes, sparse_feats)
    print(f"HybridGNN parameters: "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,} "
          "trainable (text embeddings frozen)")

    opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                           lr=LR, weight_decay=WEIGHT_DECAY)

    pos_c = train_triples[:, 0]
    pos_d = train_triples[:, 1]
    neg_c = neg_compound_ids
    neg_d = pos_d.unsqueeze(1).expand(-1, neg_c.shape[1])

    # 6) inverse-degree weighted BCE: w = 1/log(treat_degree+2), mean-normalized
    w_pos = torch.tensor(
        [1.0 / math.log(disease_degree.get(int(d), 1) + 2) for d in pos_d],
        dtype=torch.float32)
    w_pos = w_pos / w_pos.mean()
    w_neg = w_pos.unsqueeze(1).expand(-1, neg_c.shape[1])

    last_state = [None]

    def score_fn(cand_ids, disease_id):
        z, f_c = last_state[0]
        hd = model.decoder.dis(z[disease_id])
        return (f_c[cand_ids] * hd).sum(dim=1)

    section("16: HYBRID GNN TRAINING (inverse-degree weighted BCE)")
    best_val, best_state, bad_evals = -1.0, None, 0

    def save_hybrid(state, val_mrr, epoch):
        """Write current best weights immediately so a killed background
        process can never lose them."""
        torch.save({"state_dict": {k: v for k, v in state.items()
                                   if k != "epoch"},
                    "config": {"dim": DIM, "num_bases": NUM_BASES, "lr": LR,
                               "weight_decay": WEIGHT_DECAY, "seed": SEED,
                               "pos_weight": POS_WEIGHT,
                               "text_model": zs["model_name"],
                               "decoder": "asymmetric_neural",
                               "gated_rgcn": True,
                               "best_epoch": epoch},
                    "best_val_mrr": val_mrr},
                   CKPT_DIR / "final_hybrid_model.pt")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        z = model.encode(edge_index, edge_type)
        s_pos = model.score_pairs(z, pos_c, pos_d)
        s_neg = model.score_pairs(z, neg_c.reshape(-1),
                                  neg_d.reshape(-1))
        # reduction="sum" required (default "mean" + the divisor below would
        # double-reduce the loss to ~1e-6)
        loss = (POS_WEIGHT * (w_pos * F.binary_cross_entropy_with_logits(
                    s_pos, torch.ones_like(s_pos), reduction="sum")).sum()
                + (w_neg.reshape(-1) * F.binary_cross_entropy_with_logits(
                    s_neg, torch.zeros_like(s_neg), reduction="sum")).sum()) \
            / (POS_WEIGHT * w_pos.sum() + w_neg.sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f"Epoch {epoch:>3} | loss {float(loss.detach()):.4f}")

        if epoch % EVAL_EVERY == 0 or epoch == MAX_EPOCHS:
            model.eval()
            with torch.no_grad():
                z_eval = model.encode(edge_index, edge_type)
                # compound branch over ALL nodes: score_fn receives GNN node
                # ids (values up to n_nodes-1), not candidate-pool positions
                f_c = model.decoder.compound_branch(z_eval)
                last_state[0] = (z_eval, f_c)
            df_val, _ = evaluate_stratified(
                score_fn, val_triples, ckpt["disease_node_to_group"],
                candidates, known_true_pairs, verbose=False)
            mrr = float(df_val.loc["OVERALL", "MRR"])
            print(f"  [val] MRR={mrr:.4f} "
                  f"(LOW {df_val.loc['LOW', 'MRR']:.4f} "
                  f"MEDIUM {df_val.loc['MEDIUM', 'MRR']:.4f} "
                  f"HIGH {df_val.loc['HIGH', 'MRR']:.4f})")
            if mrr > best_val:
                best_val, bad_evals = mrr, 0
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
                best_state["epoch"] = epoch
                save_hybrid(best_state, best_val, epoch)
                print(f"  [checkpoint] new best val MRR {best_val:.4f} "
                      f"saved (epoch {epoch})")
            else:
                bad_evals += 1
                if bad_evals >= PATIENCE:
                    print(f"Early stopping at epoch {epoch} "
                          f"(best val MRR {best_val:.4f})")
                    break

    model.load_state_dict({k: v for k, v in best_state.items()
                           if k != "epoch"})

    section("16: HYBRID GNN — FINAL VALIDATION RESULTS")
    model.eval()
    with torch.no_grad():
        z_eval = model.encode(edge_index, edge_type)
        f_c = model.decoder.compound_branch(z_eval)
        last_state[0] = (z_eval, f_c)
    df_val, _ = evaluate_stratified(
        score_fn, val_triples, ckpt["disease_node_to_group"],
        candidates, known_true_pairs)
    print_results_table("Hybrid GNN (validation)", df_val)

    torch.save({"state_dict": {k: v for k, v in model.state_dict().items()},
                "config": {"dim": DIM, "num_bases": NUM_BASES, "lr": LR,
                           "weight_decay": WEIGHT_DECAY, "seed": SEED,
                           "pos_weight": POS_WEIGHT,
                           "text_model": zs["model_name"],
                           "decoder": "asymmetric_neural",
                           "gated_rgcn": True,
                           "best_epoch": best_state["epoch"]},
                "best_val_mrr": best_val},
               CKPT_DIR / "final_hybrid_model.pt")
    print(f"\nSaved: {CKPT_DIR / 'final_hybrid_model.pt'} "
          f"(best epoch {best_state['epoch']}, val MRR {best_val:.4f})")
    print("STAGE 16 COMPLETE.")


if __name__ == "__main__":
    main()
