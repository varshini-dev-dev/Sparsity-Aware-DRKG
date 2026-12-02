"""
13_demo_ranking.py

REVIEW-II DEMONSTRATION
-----------------------

Demonstrates:

1. Loading the frozen DRKG checkpoint
2. Selecting one test disease
3. Mapping graph node ID -> DRKG entity
4. Showing LOW / MEDIUM / HIGH information tier
5. Showing the held-out treatment edge
6. Loading the trained sparsity-aware R-GCN
7. Encoding the frozen graph
8. Scoring all candidate compounds
9. Ranking candidate drugs
10. Showing the rank of the held-out compound

This script is for demonstration only.
It does not retrain the model.
"""

# ============================================================
# IMPORTS
# ============================================================

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path

try:
    from torch_geometric.nn import RGCNConv
except ImportError:
    raise ImportError(
        "torch-geometric is required. "
        "Install the project requirements first."
    )


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT_DIR = BASE_DIR / "checkpoints"

DATA_CHECKPOINT = (
    CHECKPOINT_DIR / "splits_and_mappings.pt"
)

MODEL_CHECKPOINT = (
    CHECKPOINT_DIR / "optimized_sparsity.pt"
)


# ============================================================
# DEMO SETTINGS
# ============================================================

# We already selected this test disease during the previous
# demonstration.
SELECTED_DISEASE_NODE = 22029

# We already identified this held-out compound from the
# corresponding test treatment edge.
EXPECTED_HELD_OUT_COMPOUND = 14359

# Model configuration from 05_sparsity_aware_rgcn.py
DIM = 64
NUM_BASES = 30

TOP_K = 10


# ============================================================
# PRINT HEADER
# ============================================================

print("=" * 70)
print("REVIEW-II DEMO: DISEASE TIER + CANDIDATE RANKING")
print("=" * 70)


# ============================================================
# LOAD FROZEN DATASET
# ============================================================

print()
print("=" * 70)
print("LOADING FROZEN DATASET")
print("=" * 70)

if not DATA_CHECKPOINT.exists():

    raise FileNotFoundError(
        f"\nFrozen checkpoint not found:\n"
        f"{DATA_CHECKPOINT}"
    )

ckpt = torch.load(
    DATA_CHECKPOINT,
    map_location="cpu",
    weights_only=False,
)

print()
print("Frozen dataset loaded.")

print()
print("Number of graph nodes :",
      ckpt["n_nodes"])

print("Number of test triples:",
      len(ckpt["test_triples"]))

print("Number of cohort diseases:",
      len(ckpt["cohort_diseases"]))


# ============================================================
# HELPER: CONVERT TENSOR / NUMPY VALUES TO INT
# ============================================================

def to_int(value):

    if torch.is_tensor(value):

        return int(value.item())

    return int(value)


# ============================================================
# NODE -> DRKG ENTITY ID
# ============================================================

def node_to_entity_id(node_id):

    value = ckpt["node_entities"][node_id]

    return to_int(value)


# ============================================================
# ENTITY ID -> ENTITY NAME
# ============================================================

def entity_id_to_name(entity_id):

    mapping = ckpt["id2entity"]

    # Normal dictionary
    if entity_id in mapping:
        return mapping[entity_id]

    # Some checkpoints may store string keys
    if str(entity_id) in mapping:
        return mapping[str(entity_id)]

    return f"UNKNOWN_ENTITY_{entity_id}"


# ============================================================
# NODE -> ENTITY NAME
# ============================================================

def node_to_entity_name(node_id):

    entity_id = node_to_entity_id(node_id)

    return entity_id, entity_id_to_name(entity_id)


# ============================================================
# 1. SELECT DISEASE
# ============================================================

print()
print("=" * 70)
print("1. SELECTED TEST DISEASE")
print("=" * 70)

disease_node = SELECTED_DISEASE_NODE

disease_entity_id, disease_name = (
    node_to_entity_name(disease_node)
)

disease_group = (
    ckpt["disease_node_to_group"][disease_node]
)

print()
print("Disease node ID   :", disease_node)

print("DRKG entity ID    :", disease_entity_id)

print("Disease           :", disease_name)

print("Information group :", disease_group)


# ============================================================
# CHECK THAT IT REALLY IS A DISEASE
# ============================================================

if not disease_name.startswith("Disease::"):

    raise ValueError(
        "\nSelected graph node is not a Disease entity.\n"
        f"Node       : {disease_node}\n"
        f"Entity ID  : {disease_entity_id}\n"
        f"Entity     : {disease_name}"
    )

print()
print("✓ Selected node is a valid Disease entity.")


# ============================================================
# 2. FIND HELD-OUT TEST EDGE
# ============================================================

print()
print("=" * 70)
print("2. HELD-OUT TREATMENT EDGE")
print("=" * 70)


test_triples = ckpt["test_triples"]


# test_triples should contain:
#
# [compound_node, disease_node]
#
# Find the test edge for our selected disease.

matching_test_edges = []

for triple in test_triples:

    compound_node = to_int(triple[0])
    test_disease_node = to_int(triple[1])

    if test_disease_node == disease_node:

        matching_test_edges.append(
            (compound_node, test_disease_node)
        )


if len(matching_test_edges) == 0:

    raise ValueError(
        "No test treatment edge found for selected disease."
    )


# Prefer the compound we already selected
held_out_pair = None

for pair in matching_test_edges:

    if pair[0] == EXPECTED_HELD_OUT_COMPOUND:

        held_out_pair = pair

        break


# Otherwise use the first matching test edge
if held_out_pair is None:

    held_out_pair = matching_test_edges[0]


held_out_compound_node = held_out_pair[0]

(
    held_out_entity_id,
    held_out_compound_name,
) = node_to_entity_name(
    held_out_compound_node
)


print()
print("Disease node ID   :", disease_node)

print("Disease           :", disease_name)

print()

print("Compound node ID  :", held_out_compound_node)

print("DRKG entity ID    :", held_out_entity_id)

print("Compound          :", held_out_compound_name)

print()

print(
    "This compound-disease treatment edge belongs "
    "to the frozen TEST split."
)


# ============================================================
# 3. CANDIDATE COMPOUND POOL
# ============================================================

print()
print("=" * 70)
print("3. CANDIDATE DRUG POOL")
print("=" * 70)


candidate_ids = ckpt["compound_candidate_ids"]


# Convert to normal Python integers
candidate_ids = [
    to_int(x)
    for x in candidate_ids
]


print()
print(
    "Total candidate compounds:",
    len(candidate_ids)
)


print()
print("First 10 candidates:")


for rank, node_id in enumerate(
    candidate_ids[:10],
    start=1
):

    entity_id, entity_name = (
        node_to_entity_name(node_id)
    )

    print(
        f"{rank:2d}. "
        f"Node {node_id:<6d} -> "
        f"{entity_name}"
    )


# ============================================================
# 4. LOAD SPARSITY-AWARE R-GCN
# ============================================================

print()
print("=" * 70)
print("4. LOADING SPARSITY-AWARE R-GCN")
print("=" * 70)


if not MODEL_CHECKPOINT.exists():

    raise FileNotFoundError(
        f"\nModel checkpoint not found:\n"
        f"{MODEL_CHECKPOINT}"
    )


model_checkpoint = torch.load(
    MODEL_CHECKPOINT,
    map_location="cpu",
    weights_only=False,
)


# ============================================================
# CHECKPOINT FORMAT
# ============================================================

if "state_dict" in model_checkpoint:

    state_dict = model_checkpoint["state_dict"]

elif "model_state_dict" in model_checkpoint:

    state_dict = model_checkpoint["model_state_dict"]

else:

    # Sometimes the checkpoint itself is the state dict
    state_dict = model_checkpoint


# ============================================================
# MODEL DEFINITION
# ============================================================

class GatedRGCNLayer(nn.Module):

    def __init__(
        self,
        dim,
        n_rels,
        num_bases,
        use_self_gate=True,
    ):

        super().__init__()

        self.agg = RGCNConv(
            dim,
            dim,
            num_relations=n_rels,
            num_bases=num_bases,
            root_weight=False,
        )

        self.self_proj = nn.Linear(
            dim,
            dim,
        )

        self.use_self_gate = use_self_gate

        if use_self_gate:

            self.gate = nn.Linear(
                dim,
                1,
            )


    def forward(
        self,
        x,
        edge_index,
        edge_type,
    ):

        agg = self.agg(
            x,
            edge_index,
            edge_type,
        )

        s = self.self_proj(x)

        if not self.use_self_gate:

            return s + agg

        beta = torch.sigmoid(
            self.gate(x)
        )

        return (
            beta * s
            +
            (1.0 - beta) * agg
        )


# ============================================================
# SPARSITY-AWARE R-GCN
# ============================================================

class SparsityAwareRGCN(nn.Module):

    def __init__(
        self,
        n_nodes,
        n_rels,
        dim,
        num_bases,
        treats_rel,
        use_self_gate=True,
        use_loss_reweighting=True,
    ):

        super().__init__()

        self.inp = nn.Parameter(
            torch.empty(
                n_nodes,
                dim,
            )
        )

        nn.init.xavier_uniform_(
            self.inp
        )

        self.layer1 = GatedRGCNLayer(
            dim,
            n_rels,
            num_bases,
            use_self_gate,
        )

        self.layer2 = GatedRGCNLayer(
            dim,
            n_rels,
            num_bases,
            use_self_gate,
        )

        self.rel_vec = nn.Parameter(
            torch.empty(dim)
        )

        nn.init.normal_(
            self.rel_vec,
            std=0.01,
        )

        self.treats_rel = treats_rel

        self.use_self_gate = (
            use_self_gate
        )

        self.use_loss_reweighting = (
            use_loss_reweighting
        )


    def encode(
        self,
        edge_index,
        edge_type,
    ):

        x = F.relu(
            self.layer1(
                self.inp,
                edge_index,
                edge_type,
            )
        )

        return self.layer2(
            x,
            edge_index,
            edge_type,
        )


    def score_pairs(
        self,
        z,
        compound_ids,
        disease_ids,
    ):

        return (
            z[compound_ids]
            *
            self.rel_vec
            *
            z[disease_ids]
        ).sum(dim=1)


# ============================================================
# CREATE MODEL
# ============================================================

model = SparsityAwareRGCN(
    n_nodes=ckpt["n_nodes"],
    n_rels=ckpt["n_subrel"],
    dim=DIM,
    num_bases=NUM_BASES,
    treats_rel=ckpt["treats_local_rel"],
    use_self_gate=True,
    use_loss_reweighting=True,
)


# ============================================================
# LOAD WEIGHTS
# ============================================================

try:

    model.load_state_dict(
        state_dict,
        strict=True,
    )

except RuntimeError as error:

    print()
    print("ERROR WHILE LOADING MODEL CHECKPOINT")
    print()
    print(error)

    print()
    print("Checkpoint keys:")
    print(
        list(state_dict.keys())
        [:20]
    )

    raise


model.eval()


print()
print("✓ Sparsity-aware R-GCN checkpoint loaded.")

print(
    "Self-information gate   : ON"
)

print(
    "Loss reweighting        : ON"
)

print(
    "Embedding dimension     :",
    DIM
)

print(
    "Number of bases         :",
    NUM_BASES
)


# ============================================================
# 5. BUILD GRAPH
# ============================================================

print()
print("=" * 70)
print("5. ENCODING FROZEN DRKG GRAPH")
print("=" * 70)


edge_index = ckpt["gnn_edge_index"]

edge_type = ckpt["gnn_edge_type"]


# Ensure CPU tensors
edge_index = edge_index.long().cpu()

edge_type = edge_type.long().cpu()


print()
print(
    "Graph edges:",
    edge_index.shape[1]
)

print(
    "Edge types :",
    edge_type.shape[0]
)


# ============================================================
# GRAPH ENCODING
# ============================================================

with torch.no_grad():

    embeddings = model.encode(
        edge_index,
        edge_type,
    )


print()

print(
    "Entity embedding shape:",
    tuple(embeddings.shape)
)

print(
    "✓ Frozen graph encoded."
)


# ============================================================
# 6. SCORE ALL CANDIDATE DRUGS
# ============================================================

print()
print("=" * 70)
print("6. RANKING CANDIDATE DRUGS")
print("=" * 70)


candidate_tensor = torch.tensor(
    candidate_ids,
    dtype=torch.long,
)


disease_tensor = torch.full(
    (
        len(candidate_ids),
    ),
    disease_node,
    dtype=torch.long,
)


print()
print(
    "Scoring",
    len(candidate_ids),
    "candidate compounds"
)

print(
    "for disease:",
    disease_name
)


with torch.no_grad():

    scores = model.score_pairs(
        embeddings,
        candidate_tensor,
        disease_tensor,
    )


# ============================================================
# SCORE DIRECTION
# ============================================================
#
# Your proposed model uses:
#
# score = <compound, relation, disease>
#
# Higher score = stronger predicted treatment
#
# Therefore we sort descending.
# ============================================================

sorted_indices = torch.argsort(
    scores,
    descending=True,
)


# ============================================================
# 7. DISPLAY TOP CANDIDATES
# ============================================================

print()
print("=" * 70)
print("7. TOP CANDIDATE DRUGS")
print("=" * 70)


print()

print(
    f"{'Rank':<8}"
    f"{'Node ID':<12}"
    f"{'Entity':<38}"
    f"Score"
)

print("-" * 90)


top_indices = (
    sorted_indices[:TOP_K]
)


for rank, index in enumerate(
    top_indices,
    start=1
):

    index = int(index)

    node_id = candidate_ids[index]

    score = float(
        scores[index]
    )

    entity_id, entity_name = (
        node_to_entity_name(node_id)
    )

    print(
        f"{rank:<8}"
        f"{node_id:<12}"
        f"{entity_name:<38}"
        f"{score:.6f}"
    )


# ============================================================
# 8. FIND HELD-OUT COMPOUND RANK
# ============================================================

print()
print("=" * 70)
print("8. HELD-OUT COMPOUND RANK")
print("=" * 70)


matches = [
    i
    for i, node_id in enumerate(candidate_ids)
    if node_id == held_out_compound_node
]


if len(matches) == 0:

    print()
    print(
        "WARNING: Held-out compound is not "
        "present in the candidate pool."
    )

else:

    target_index = matches[0]

    target_score = float(
        scores[target_index]
    )

    # Descending ranking
    rank = (
        int(
            (
                scores
                >
                scores[target_index]
            ).sum()
        )
        + 1
    )

    print()

    print(
        "Held-out compound :",
        held_out_compound_name
    )

    print(
        "Compound node     :",
        held_out_compound_node
    )

    print(
        "Target score      :",
        f"{target_score:.6f}"
    )

    print(
        "Rank              :",
        f"{rank} / {len(candidate_ids)}"
    )


    # --------------------------------------------------------
    # Check whether it appeared in top 10
    # --------------------------------------------------------

    if rank <= TOP_K:

        print()

        print(
            f"✓ Held-out compound appears in "
            f"TOP-{TOP_K}."
        )

    else:

        print()

        print(
            f"ℹ Held-out compound is ranked "
            f"outside TOP-{TOP_K}."
        )


# ============================================================
# 9. FINAL DEMO SUMMARY
# ============================================================

print()
print("=" * 70)
print("9. DEMO SUMMARY")
print("=" * 70)

print()

print(
    "Disease node       :",
    disease_node
)

print(
    "Disease entity     :",
    disease_name
)

print(
    "Information tier   :",
    disease_group
)

print(
    "Candidate pool     :",
    len(candidate_ids)
)

print(
    "Held-out compound  :",
    held_out_compound_name
)

if len(matches) > 0:

    print(
        "Held-out rank      :",
        f"{rank} / {len(candidate_ids)}"
    )

print()

print(
    "✓ Disease tier assignment demonstrated."
)

print(
    "✓ Candidate scoring demonstrated."
)

print(
    "✓ Candidate ranking demonstrated."
)

print(
    "✓ Held-out test compound identified."
)

print()

print("=" * 70)
print("REVIEW-II RANKING DEMO COMPLETE")
print("=" * 70)