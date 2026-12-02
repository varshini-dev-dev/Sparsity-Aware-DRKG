"""
models/upgraded_repurposing_model.py

Upgraded Drug Repurposing Hybrid Architecture:
1. Relation-Aware Treatment Modeling (Gated R-GCN with relation scaling)
2. Sparsity-Aware Multimodal Gating (combines GNN topology and frozen MiniLM text embeddings)
3. Asymmetric Neural Decoder with relation-specific treatment alignment
4. Contrastive InfoNCE / Margin Ranking Loss with hard negative sampling
"""

import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import the reviewed GatedRGCNLayer from stage 11
import importlib.util
_BASE_DIR = Path(__file__).resolve().parent.parent
_SPEC11 = importlib.util.spec_from_file_location(
    "stage11_model", _BASE_DIR / "11_optimized_sparsity.py")
stage11 = importlib.util.module_from_spec(_SPEC11)
_SPEC11.loader.exec_module(stage11)


class UpgradedAsymmetricDecoder(nn.Module):
    """
    Asymmetric Neural Decoder with learnable treatment relation alignment:
    score(c, d) = < f_c(z_c) * w_treats, g_d(z_d) >
    Allows precomputing the compound branch for rapid ranking across 24,313 candidates.
    Matches the baseline layer structure (Linear -> ReLU -> Linear) so weights can be transferred.
    """
    def __init__(self, dim):
        super().__init__()
        self.comp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )
        self.dis = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )
        self.w_treats = nn.Parameter(torch.ones(dim))

    def compound_branch(self, z_c):
        """Precomputes f_c(z_c) * w_treats for all candidates."""
        return self.comp(z_c) * self.w_treats

    def disease_branch(self, z_d):
        return self.dis(z_d)

    def forward(self, z_c, z_d):
        hc = self.comp(z_c) * self.w_treats
        hd = self.dis(z_d)
        return (hc * hd).sum(dim=1)


class SparsityMultimodalGate(nn.Module):
    """
    Sparsity-aware gating mechanism:
    Computes an adaptive blending weight g in [0, 1] per dimension based on
    semantic features and graph degree features.
    - Low-degree / data-starved diseases: g -> 0 (heavier reliance on text embeddings)
    - High-degree / well-connected diseases: g -> 1 (heavier reliance on GNN topology)
    """
    def __init__(self, dim, sparsity_dim=2):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(dim + sparsity_dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )
        # Initialize bias towards GNN structure while allowing gradient flow
        nn.init.constant_(self.gate_net[2].bias, 1.5)

    def forward(self, z_gnn, z_sem, sparsity_feats):
        gate_input = torch.cat([z_sem, sparsity_feats], dim=1)
        g = self.gate_net(gate_input)
        return g * z_gnn + (1.0 - g) * z_sem


class UpgradedRepurposingModel(nn.Module):
    """
    Upgraded Hybrid Repurposing Architecture:
    - Frozen all-MiniLM-L6-v2 text embeddings (97,238 entities -> GNN node space)
    - 2-layer GatedRGCN with self-information gates (+1.0 bias init)
    - Sparsity-aware multimodal gating for disease representations
    - Asymmetric neural decoder with fast precomputed candidate scoring
    """
    def __init__(self, n_nodes, n_rels, dim=64, num_bases=30, treats_rel=22,
                 text_emb=None, sparse_feats=None, use_multimodal_gate=True):
        super().__init__()
        self.dim = dim
        self.n_nodes = n_nodes
        self.n_rels = n_rels
        self.treats_rel = treats_rel
        self.use_multimodal_gate = use_multimodal_gate

        # 1. Frozen zero-shot text embeddings (buffer, no gradients)
        text_emb = text_emb.detach().clone().requires_grad_(False)
        self.register_buffer("text_emb", text_emb)
        self.text_dim = text_emb.shape[1]

        # 2. Sparsity features (buffer, no gradients)
        sparse_feats = sparse_feats.detach().clone().requires_grad_(False)
        self.register_buffer("sparse_feats", sparse_feats)

        # 3. Projector & Input fusion
        self.projector = nn.Linear(self.text_dim, dim)
        self.fusion = nn.Sequential(
            nn.Linear(dim + 2, 128),
            nn.ReLU(),
            nn.Linear(128, dim)
        )

        # 4. Relation-aware Gated R-GCN message passing
        self.layer1 = stage11.GatedRGCNLayer(dim, n_rels, num_bases, use_self_gate=True)
        self.layer2 = stage11.GatedRGCNLayer(dim, n_rels, num_bases, use_self_gate=True)

        # 5. Multimodal gating
        if self.use_multimodal_gate:
            self.multimodal_gate = SparsityMultimodalGate(dim, sparsity_dim=2)
            self.sem_projector = nn.Sequential(
                nn.Linear(self.text_dim, dim),
                nn.ReLU(),
                nn.Linear(dim, dim)
            )

        # 6. Asymmetric Neural Decoder
        self.decoder = UpgradedAsymmetricDecoder(dim)

    def input_features(self):
        text_proj = self.projector(self.text_emb)
        return self.fusion(torch.cat([text_proj, self.sparse_feats], dim=1))

    def encode(self, edge_index, edge_type):
        x = self.input_features()
        x = F.relu(self.layer1(x, edge_index, edge_type))
        z_gnn = self.layer2(x, edge_index, edge_type)

        if self.use_multimodal_gate:
            z_sem = self.sem_projector(self.text_emb)
            z_fused = self.multimodal_gate(z_gnn, z_sem, self.sparse_feats)
            return z_fused
        return z_gnn

    def score_pairs(self, z, comp_ids, dis_ids):
        return self.decoder(z[comp_ids], z[dis_ids])


def compute_infonce_ranking_loss(s_pos, s_negs, weights=None, temperature=0.1, margin=0.5):
    """
    Multi-negative InfoNCE ranking loss combined with margin ranking regularization.
    Forces positive therapeutic scores to rank strictly above all hard and random negatives.
    
    Args:
      s_pos: (B,) positive scores
      s_negs: (B, K) negative scores for K negatives per positive
      weights: (B,) per-triple importance weights (e.g. inverse-degree weighted)
      temperature: softmax temperature scaling
      margin: margin penalty parameter
    """
    logits = torch.cat([s_pos.unsqueeze(1), s_negs], dim=1) / temperature  # (B, 1 + K)
    labels = torch.zeros(s_pos.size(0), dtype=torch.long, device=s_pos.device)  # Positive is index 0

    infonce_loss = F.cross_entropy(logits, labels, reduction='none')

    # Add margin ranking penalty: max(0, margin - (s_pos - s_neg))
    diff = s_pos.unsqueeze(1) - s_negs
    margin_loss = F.relu(margin - diff).mean(dim=1)

    total_loss = infonce_loss + 0.5 * margin_loss

    if weights is not None:
        total_loss = (total_loss * weights).sum() / weights.sum()
    else:
        total_loss = total_loss.mean()

    return total_loss
