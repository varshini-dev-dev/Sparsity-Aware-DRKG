"""
05_sparsity_aware_rgcn.py — Stage 5: sparsity-aware drug-encoder (D7, main
research contribution). REWRITTEN per updated methodology: the encoder is now a
sparsity-aware multi-head relational GAT over frozen TransE features (the class
keeps the pipeline-facing name of the stage; see SparsityAwareGAT below).

Research question:
    "Does a sparsity-aware R-GCN improve drug-candidate ranking for
     low-information diseases compared with TransE, ComplEx and vanilla R-GCN,
     while maintaining performance for better-connected diseases?"

THE FOUR UPGRADES (all toggleable via constructor flags so the SAME class
serves every ablation configuration in stage 06):

  (1) MLP FEATURE FUSION (use_feature_fusion=True)
      Input features = MLP([ frozen TransE 64-D embedding || 2-D structural
      sparsity features ]) computed per node BEFORE message passing.
      The 2-D sparsity features are graph-structural, computed once from the
      GNN training graph: [ log(1 + degree), 1 / (1 + degree) ]. TransE
      embeddings come from the stage-02 checkpoint and are FROZEN (buffer).

  (2) MULTI-HEAD RELATIONAL GRAPH ATTENTION (replaces the vanilla R-GCN)
      Per edge, per head: logit = <Wq x_dst, Wk x_src>/sqrt(dh) + relation bias
      + degree bias (below); softmax over a node's INCOMING edges; messages
      carry a relation-specific value offset. This lets the model learn to
      down-weight uninformative generic hub neighbours at attention time.

  (3) INVERSE-DEGREE ATTENTION WEIGHTING (use_degree_weighting=True)
      Each attention logit gets a learnable per-head scaled bias
          w_h * ( -log(1 + degree(src)) ),
      which aggressively boosts the attention paid to rare, low-degree
      neighbours (and suppresses hub nodes).

  (4) SELF-ADVERSARIAL MARGIN LOSS (loss_type="adv_margin", like RotatE)
      With decoder scores s (higher = better) and margin gamma:
          L = -log sigmoid(gamma + s_pos)
              - sum_k p_k * log sigmoid(-s_neg_k - gamma),
          p_k = softmax(s_neg)_k  (detached self-adversarial weights)
      Hard negatives (high score) get large weights -> hard negative mining.
      Per-triple sparsity reweighting w = 1/log(treatment_degree + 2)
      (use_loss_reweighting=True) is still applied on top.

MEMORY EFFICIENCY (CPU, ~68K nodes / 666K edges): attention is computed
EDGE-WISE only — no N x N dense attention anywhere; per-head loops keep peak
transient tensors at (E, dh) ~ 43 MB; softmax uses scatter max/sum; messages
are aggregated with index_add. Total peak well under 1 GB.

Run AFTER: 01_data_prep.py AND 02_transe_baseline.py (frozen TransE features)
Run BEFORE: 06_ablation.py, 07_evaluation.py, 08_path_explanation.py
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kg_common import (CKPT_DIR, section, require_checkpoints,
                       load_splits, evaluate_stratified, print_results_table,
                       set_seed)

SEED = 42
DIM = 64
HEADS = 4
LR = 0.005
WEIGHT_DECAY = 1e-5
MAX_EPOCHS = 30
EVAL_EVERY = 5
PATIENCE = 4
# RotatE-style margins are tuned for unbounded DISTANCE scores; DistMult inner
# products start near 0, so a large gamma would saturate the sigmoid and kill
# early gradients. gamma is learnable and grows as scores separate.
ADV_MARGIN_GAMMA_INIT = 2.0


# ==========================================================================
# Input features: frozen TransE embeddings + 2-D structural sparsity features
# ==========================================================================
def build_node_sparsity_features(ckpt):
    """2-D per-node sparsity features from the GNN training graph:
    f1 = log(1 + total degree), f2 = 1 / (1 + total degree)."""
    edge_index = ckpt["gnn_edge_index"]
    n_nodes = ckpt["n_nodes"]
    deg = torch.zeros(n_nodes, dtype=torch.float32)
    deg.index_add_(0, edge_index[0],
                   torch.ones(len(edge_index[0]), dtype=torch.float32))
    deg.index_add_(0, edge_index[1],
                   torch.ones(len(edge_index[0]), dtype=torch.float32))
    f1 = torch.log1p(deg).unsqueeze(1)                 # [N, 1]
    f2 = (1.0 / (1.0 + deg)).unsqueeze(1)              # [N, 1]
    return torch.cat([f1, f2], dim=1)                  # [N, 2]


def load_transe_features(ckpt):
    """Frozen 64-D TransE entity embeddings (stage 02), aligned to the node
    index space of stage 01."""
    tr = torch.load(CKPT_DIR / "transe_model.pt", weights_only=False)
    ent = tr["ent"].detach()
    assert ent.shape[0] == ckpt["n_nodes"] and ent.shape[1] == DIM
    return ent


# ==========================================================================
# (2)+(3) Multi-head relational graph attention with inverse-degree weighting
# ==========================================================================
class RelationalGATLayer(nn.Module):
    """One multi-head GAT layer over a multi-relational edge set.

    attention logit (edge e: src->dst, head h):
        <Wq x_dst, Wk x_src> / sqrt(dh) + rel_bias[r, h]
        + w_h * deg_bias[src]              (only if use_degree_weighting)
    where deg_bias[u] = -log(1 + degree(u)) — the inverse-degree weighting that
    aggressively boosts attention to rare low-degree sources.

    message (per head): Wv_h x_src + rel_val[r] ; aggregated with softmaxed
    attention over incoming edges; output = x + Wo(concat heads) (residual).
    """

    def __init__(self, dim, n_rels, heads, use_degree_weighting,
                 deg_bias=None):
        super().__init__()
        assert dim % heads == 0
        self.dim, self.heads, self.dh = dim, heads, dim // heads
        self.use_degree_weighting = use_degree_weighting
        self.Wq = nn.Parameter(torch.empty(dim, dim))
        self.Wk = nn.Parameter(torch.empty(dim, dim))
        self.Wv = nn.Parameter(torch.empty(dim, dim))
        self.Wo = nn.Parameter(torch.empty(dim, dim))
        for w in (self.Wq, self.Wk, self.Wv, self.Wo):
            torch.nn.init.xavier_uniform_(w)
        self.rel_bias = nn.Parameter(torch.zeros(n_rels, heads))
        self.rel_val = nn.Parameter(torch.empty(n_rels, dim))
        torch.nn.init.normal_(self.rel_val, std=0.01)
        self.scale = 1.0 / math.sqrt(self.dh)
        if use_degree_weighting:
            # learnable per-head scale, initialized at 1.0 ("aggressive")
            self.deg_scale = nn.Parameter(torch.ones(heads))
            self.register_buffer("deg_bias", deg_bias)  # (N,) precomputed

    def forward(self, x, edge_index, edge_type):
        src, dst = edge_index[0], edge_index[1]
        E = len(src)
        N, H, dh = x.shape[0], self.heads, self.dh
        device = x.device

        alphas = torch.empty(E, H, dtype=x.dtype)
        for h in range(H):
            sl = slice(h * dh, (h + 1) * dh)
            q = x @ self.Wq[:, sl]                       # [N, dh]
            k = x @ self.Wk[:, sl]                       # [N, dh]
            logit = (q[dst] * k[src]).sum(-1) * self.scale   # [E]
            logit = logit + self.rel_bias[edge_type, h]
            if self.use_degree_weighting:
                logit = logit + self.deg_scale[h] * self.deg_bias[src]
            alphas[:, h] = logit
        # per-dst softmax over incoming edges (scatter max / scatter sum).
        # The max is a constant (standard log-sum-exp trick) -> no_grad.
        dst_eh = dst.view(E, 1).expand(E, H).contiguous()
        with torch.no_grad():
            mx = torch.full((N, H), float("-inf"), dtype=x.dtype)
            mx.scatter_reduce_(0, dst_eh, alphas.detach(), reduce="amax",
                               include_self=True)
        p = torch.exp(alphas - mx[dst])                 # [E, H]
        denom = torch.zeros(N, H, dtype=x.dtype)
        denom.index_add_(0, dst, p)
        alphas = p / denom[dst].clamp_min(1e-16)        # [E, H]

        out_parts = []
        rel_all = self.rel_val[edge_type].view(E, H, dh)
        for h in range(H):
            sl = slice(h * dh, (h + 1) * dh)
            v = x @ self.Wv[:, sl]                      # [N, dh]
            msg = v[src] + rel_all[:, h, :]            # [E, dh] message
            msg = msg * alphas[:, h].unsqueeze(1)       # attention-weighted
            o = torch.zeros(N, dh, dtype=x.dtype)
            o.index_add_(0, dst, msg)                  # aggregate per dst
            out_parts.append(o)
        out = torch.cat(out_parts, dim=1)              # [N, dim]
        return x + out @ self.Wo


# ==========================================================================
# (1) MLP feature fusion + the full sparsity-aware encoder
# ==========================================================================
class SparsityAwareGAT(nn.Module):
    """Sparsity-aware encoder:

        input   = MLP([frozen TransE 64-D || 2-D sparsity features])   (upgrade 1)
        layers  = 2 x RelationalGATLayer (multi-head relational GAT)   (upgrade 2)
                  with inverse-degree attention weighting               (upgrade 3)
        decoder = DistMult-style: score(c, d) = sum(z_c * r_treats * z_d)

    loss_type: "adv_margin" (upgrades 4) or "bce" (ablation)."""

    def __init__(self, n_nodes, n_rels, dim, heads, treats_rel,
                 transe_emb, sparse_feats,
                 use_feature_fusion=True, use_degree_weighting=True,
                 use_loss_reweighting=True, loss_type="adv_margin"):
        super().__init__()
        self.use_feature_fusion = use_feature_fusion
        self.use_loss_reweighting = use_loss_reweighting
        self.loss_type = loss_type
        self.treats_rel = treats_rel
        assert transe_emb.shape == (n_nodes, dim)
        assert sparse_feats.shape == (n_nodes, 2)
        self.register_buffer("transe_emb", transe_emb)      # frozen (64-D)
        self.register_buffer("sparse_feats", sparse_feats)  # frozen (2-D)
        if use_feature_fusion:
            # MLP fusion of [64-D TransE || 2-D sparsity] -> 64-D
            self.fusion = nn.Sequential(
                nn.Linear(dim + 2, 128), nn.ReLU(),
                nn.Linear(128, dim))
        self.deg_bias = None
        self.layer1 = None  # constructed in fit_degree_buffers (needs deg)
        self.layer2 = None
        self.rel_vec = nn.Parameter(torch.empty(dim))
        torch.nn.init.normal_(self.rel_vec, std=0.01)
        self.gamma = nn.Parameter(torch.tensor(float(ADV_MARGIN_GAMMA_INIT)))
        self._n_rels = n_rels
        self._dim, self._heads = dim, heads
        self._use_dw = use_degree_weighting

    def build_layers(self, deg_bias):
        """Called by the training routine with the degree bias of the GNN
        training graph (keeps the constructor cheap and reusable at eval)."""
        self.deg_bias = deg_bias
        self.layer1 = RelationalGATLayer(self._dim, self._n_rels, self._heads,
                                         self._use_dw, deg_bias)
        self.layer2 = RelationalGATLayer(self._dim, self._n_rels, self._heads,
                                         self._use_dw, deg_bias)
        return self

    def input_features(self):
        if self.use_feature_fusion:
            return self.fusion(torch.cat([self.transe_emb, self.sparse_feats],
                                         dim=1))
        return self.transe_emb.clone()

    def encode(self, edge_index, edge_type):
        x = self.input_features()
        x = F.relu(self.layer1(x, edge_index, edge_type))
        return self.layer2(x, edge_index, edge_type)

    def score_pairs(self, z, compound_ids, disease_ids):
        return (z[compound_ids] * self.rel_vec * z[disease_ids]).sum(dim=1)

    def loss(self, s_pos, s_neg, weights):
        """(4) Self-adversarial margin loss (RotatE-style), optionally
        weighted per triple by the sparsity reweighting weights.
            L = -log sig(gamma + s_pos)
                - sum_k p_k * log sig(-s_neg_k - gamma),
                p = softmax(s_neg).detach()
        Returns scalar. With loss_type="bce": weighted BCE (ablation)."""
        if self.loss_type == "adv_margin":
            p_neg = torch.softmax(s_neg, dim=1).detach()
            l_pos = -F.logsigmoid(self.gamma + s_pos)
            l_neg = -F.logsigmoid(-s_neg - self.gamma)
            per_triple = l_pos + (p_neg * l_neg).sum(dim=1)
        else:  # "bce" ablation (same weighted balance as the old pipeline)
            per_triple = (10.0 * F.binary_cross_entropy_with_logits(
                s_pos, torch.ones_like(s_pos), reduction="none")
                + F.binary_cross_entropy_with_logits(
                    s_neg, torch.zeros_like(s_neg), reduction="none")
                .sum(dim=1)) / 11.0
        if weights is not None:
            return (weights * per_triple).sum() / weights.sum()
        return per_triple.mean()


def build_model(ckpt, use_feature_fusion=True, use_degree_weighting=True,
                use_loss_reweighting=True, loss_type="adv_margin"):
    """Factory used by stages 05/06/07/08 — one place, consistent flags."""
    transe = load_transe_features(ckpt)
    sparse = build_node_sparsity_features(ckpt)
    model = SparsityAwareGAT(
        ckpt["n_nodes"], ckpt["n_subrel"], DIM, HEADS,
        ckpt["treats_local_rel"], transe, sparse,
        use_feature_fusion=use_feature_fusion,
        use_degree_weighting=use_degree_weighting,
        use_loss_reweighting=use_loss_reweighting,
        loss_type=loss_type)
    # degree bias from the GNN training graph
    edge_index = ckpt["gnn_edge_index"]
    deg = torch.zeros(ckpt["n_nodes"])
    deg.index_add_(0, edge_index[0], torch.ones(len(edge_index[0])))
    deg.index_add_(0, edge_index[1], torch.ones(len(edge_index[0])))
    deg_bias = -torch.log1p(deg)
    return model.build_layers(deg_bias)


# ==========================================================================
# Shared training routine (used by stage 05 and by stage 06 ablations)
# ==========================================================================
def train_sparsity_model(ckpt, name,
                        use_feature_fusion=True, use_degree_weighting=True,
                        use_loss_reweighting=True, loss_type="adv_margin",
                        max_epochs=MAX_EPOCHS):
    edge_index = ckpt["gnn_edge_index"]
    edge_type = ckpt["gnn_edge_type"]
    train_triples = ckpt["train_triples"]
    val_triples = ckpt["val_triples"]
    neg_compound_ids = ckpt["neg_compound_ids"]
    candidates = ckpt["compound_candidate_ids"]
    known_true_pairs = ckpt["known_true_pairs"]
    disease_degree = ckpt["disease_node_degree"]

    model = build_model(ckpt, use_feature_fusion, use_degree_weighting,
                        use_loss_reweighting, loss_type)
    opt = torch.optim.Adam(model.parameters(), lr=LR,
                           weight_decay=WEIGHT_DECAY)

    pos_c = train_triples[:, 0]
    pos_d = train_triples[:, 1]
    neg_c = neg_compound_ids
    neg_d = pos_d.unsqueeze(1).expand(-1, neg_c.shape[1])

    # ---- per-triple loss reweighting: 1 / log(degree + 2), mean-normalized ----
    w_pos = torch.tensor(
        [1.0 / math.log(disease_degree.get(int(d), 1) + 2)
         for d in pos_d], dtype=torch.float32)
    w_pos = w_pos / w_pos.mean()
    if not use_loss_reweighting:
        w_pos = None

    last_z = [None]

    def score_fn(cand_ids, disease_id):
        z = last_z[0]
        d = torch.full((len(cand_ids),), int(disease_id), dtype=torch.long)
        return model.score_pairs(z, cand_ids, d)

    best_val, best_state, bad_evals = -1.0, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        z = model.encode(edge_index, edge_type)
        s_pos = model.score_pairs(z, pos_c, pos_d)
        s_neg = model.score_pairs(z, neg_c.reshape(-1), neg_d.reshape(-1)) \
            .view(len(pos_c), -1)
        loss = model.loss(s_pos, s_neg, w_pos)
        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f"[{name}] Epoch {epoch:>3} | loss {float(loss):.4f}")

        if epoch % EVAL_EVERY == 0 or epoch == max_epochs:
            model.eval()
            with torch.no_grad():
                last_z[0] = model.encode(edge_index, edge_type)
            df_val, _ = evaluate_stratified(
                score_fn, val_triples, ckpt["disease_node_to_group"],
                candidates, known_true_pairs, verbose=False)
            mrr = float(df_val.loc["OVERALL", "MRR"])
            print(f"  [{name}][val] MRR={mrr:.4f} "
                  f"(LOW {df_val.loc['LOW', 'MRR']:.4f} "
                  f"MEDIUM {df_val.loc['MEDIUM', 'MRR']:.4f} "
                  f"HIGH {df_val.loc['HIGH', 'MRR']:.4f})")
            if mrr > best_val:
                best_val, bad_evals = mrr, 0
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
                best_state["epoch"] = epoch
            else:
                bad_evals += 1
                if bad_evals >= PATIENCE:
                    print(f"[{name}] Early stopping at epoch {epoch} "
                          f"(best val MRR {best_val:.4f})")
                    break

    model.load_state_dict({k: v for k, v in best_state.items()
                           if k != "epoch"})
    return model, best_state, best_val


def main():
    section("05: SPARSITY-AWARE GAT ENCODER — SETUP")
    require_checkpoints([CKPT_DIR / "splits_and_mappings.pt",
                         CKPT_DIR / "transe_model.pt"])
    set_seed(SEED)
    ckpt = load_splits()
    print("Architecture: MLP fusion(frozen TransE 64-D || 2-D sparsity feats)")
    print("            -> 2 x multi-head relational GAT (heads=%d) with" % HEADS)
    print("               inverse-degree attention weighting, DistMult decoder")
    print("Loss: self-adversarial margin (RotatE-style) + sparsity reweighting")
    print("Input: frozen TransE embeddings from stage 02 (transe_model.pt)")

    section("05: SPARSITY-AWARE GAT TRAINING")
    model, best_state, best_val = train_sparsity_model(
        ckpt, name="sparsity-aware",
        use_feature_fusion=True, use_degree_weighting=True,
        use_loss_reweighting=True, loss_type="adv_margin")

    section("05: SPARSITY-AWARE GAT — FINAL VALIDATION RESULTS")
    edge_index = ckpt["gnn_edge_index"]
    edge_type = ckpt["gnn_edge_type"]
    candidates = ckpt["compound_candidate_ids"]
    val_triples = ckpt["val_triples"]

    last_z = [None]

    def score_fn(cand_ids, disease_id):
        z = last_z[0]
        d = torch.full((len(cand_ids),), int(disease_id), dtype=torch.long)
        return model.score_pairs(z, cand_ids, d)

    model.eval()
    with torch.no_grad():
        last_z[0] = model.encode(edge_index, edge_type)
    df_val, _ = evaluate_stratified(
        score_fn, val_triples, ckpt["disease_node_to_group"],
        candidates, ckpt["known_true_pairs"])
    print_results_table("Sparsity-aware GAT (validation)", df_val)

    torch.save({"state_dict": {k: v for k, v in model.state_dict().items()},
                "config": {"dim": DIM, "heads": HEADS, "lr": LR,
                           "weight_decay": WEIGHT_DECAY, "seed": SEED,
                           "use_feature_fusion": True,
                           "use_degree_weighting": True,
                           "use_loss_reweighting": True,
                           "loss_type": "adv_margin",
                           "best_epoch": best_state["epoch"]},
                "best_val_mrr": best_val},
               CKPT_DIR / "sparsity_aware_rgcn.pt")
    print(f"\nSaved: {CKPT_DIR / 'sparsity_aware_rgcn.pt'} "
          f"(best epoch {best_state['epoch']}, val MRR {best_val:.4f})")
    print("STAGE 05 COMPLETE.")


if __name__ == "__main__":
    main()
