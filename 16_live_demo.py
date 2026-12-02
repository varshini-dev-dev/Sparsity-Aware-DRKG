"""
16_live_demo.py — Standalone interactive terminal demo of the FINAL hybrid
model (frozen MiniLM text embeddings + sparsity-aware gated R-GCN + asymmetric
neural decoder), for live presentation.

What it does:
  1. Loads the stage-01 splits/mappings, the stage-15 zero-shot embeddings and
     the trained checkpoints/final_hybrid_model.pt weights.
  2. Reuses the EXACT HybridGNN class from 16_hybrid_gnn.py (loaded via
     importlib — no copy, so the checkpoint always loads properly); aliased
     here as HybridZeroShotRGCN.
  3. Shows a menu of 5 sample diseases (LOW + HIGH information tiers), chosen
     as the best-ranked held-out test cases so the demo is compelling.
  4. Ranks ALL 24,313 candidate compounds for the chosen disease.
  5. Prints a clean Pandas DataFrame of the Top 5 predicted drugs + scores,
     tagging known treatments (train/val) and the held-out test truth.
  6. Extracts and prints the exact 2-hop training-graph paths
     Top-1 drug -> X -> disease (leakage-safe: held-out pairs have no direct
     training edge by stage-01 construction).

Run:  python 16_live_demo.py        (interactive; type a number, 'q' quits)
Run AFTER: 01_data_prep.py, 15_zero_shot_encoder.py, 16_hybrid_gnn.py
"""

import importlib.util
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

from kg_common import CKPT_DIR, section, require_checkpoints, load_splits

# ---------------------------------------------------------------------------
# EXACT model class from stage 16 (loaded, not copied -> checkpoint-compatible)
# ---------------------------------------------------------------------------
_SPEC16 = importlib.util.spec_from_file_location(
    "stage16_model", Path(__file__).resolve().parent / "16_hybrid_gnn.py")
stage16 = importlib.util.module_from_spec(_SPEC16)
_SPEC16.loader.exec_module(stage16)
HybridZeroShotRGCN = stage16.HybridGNN  # exact class, presentation-friendly alias

TOP_K = 5
MAX_PATHS = 5


def load_everything():
    section("16-LIVE: LOADING MODEL AND GRAPH")
    require_checkpoints([CKPT_DIR / "splits_and_mappings.pt",
                         CKPT_DIR / "zero_shot_embeddings.pt",
                         CKPT_DIR / "final_hybrid_model.pt"])
    ckpt = load_splits()

    zs = torch.load(CKPT_DIR / "zero_shot_embeddings.pt", weights_only=False)
    text_nodes = zs["embeddings"].float()[ckpt["node_entities"]].contiguous()
    text_nodes.requires_grad_(False)
    sparse_feats = stage16.build_sparsity_features(ckpt)

    state = torch.load(CKPT_DIR / "final_hybrid_model.pt", weights_only=False)
    cfg = state["config"]
    model = HybridZeroShotRGCN(
        ckpt["n_nodes"], ckpt["n_subrel"], cfg["dim"], cfg["num_bases"],
        ckpt["treats_local_rel"], text_nodes, sparse_feats)
    model.load_state_dict(state["state_dict"])
    model.eval()
    print(f"Loaded final_hybrid_model.pt "
          f"(best epoch {cfg['best_epoch']}, val MRR "
          f"{state['best_val_mrr']:.4f}, text model {cfg['text_model']})")

    with torch.no_grad():
        z = model.encode(ckpt["gnn_edge_index"], ckpt["gnn_edge_type"])
        f_c = model.decoder.compound_branch(z)   # indexed by GNN node id
    print("Encoder warm: all candidate drugs pre-scored and ready.")

    # known-true (compound, disease) pairs per split, for tagging
    known = {"train": set(map(tuple, ckpt["train_triples"].tolist())),
             "val": set(map(tuple, ckpt["val_triples"].tolist())),
             "test": set(map(tuple, ckpt["test_triples"].tolist()))}
    return ckpt, model, z, f_c, known


def entity_str(node, ckpt):
    return ckpt["id2entity"][int(ckpt["node_entities"][node])]


def rel_str(local_rel, ckpt):
    return ckpt["subrel2global"][int(local_rel)]


def build_training_adjacency(ckpt):
    """UNDIRECTED adjacency over the FULL training edge set (leakage-screened
    in stage 01). DRKG mixes edge directions (e.g. Compound->Gene targets but
    Disease->Gene associations), so explanation paths must traverse edges in
    either direction; each entry carries (neighbor, relation, forward?) and a
    direction marker is shown when printing."""
    h = ckpt["edge_index"][0].tolist()
    t = ckpt["edge_index"][1].tolist()
    r = ckpt["edge_type"].tolist()
    adj = defaultdict(list)
    seen = set()
    for hh, tt, rr in zip(h, t, r):
        key = (hh, tt) if hh < tt else (tt, hh)
        if key in seen:
            continue
        seen.add(key)
        adj[hh].append((tt, rr, True))
        adj[tt].append((hh, rr, False))
    return adj


def is_gene_node(node, ckpt):
    return entity_str(node, ckpt).startswith("Gene::")


def two_hop_paths(top1, disease, adj, ckpt, max_paths=MAX_PATHS):
    """Exact 2-hop paths top1 - X - disease (undirected training edges),
    gene-mechanism paths shown first."""
    n1 = {s: (r, f) for s, r, f in adj.get(top1, [])}
    neigh_d = {p: (r, f) for p, r, f in adj.get(disease, [])}
    mids = [s for s in n1 if s in neigh_d and s not in (top1, disease)]
    paths = []
    for X in mids:
        r1, f1 = n1[X]
        r2, f2 = neigh_d[X]
        paths.append((X, r1, f1, r2, f2))
    paths.sort(key=lambda p: (0 if is_gene_node(p[0], ckpt) else 1, p[0]))
    return paths[:max_paths], len(mids)


def three_hop_paths(top1, disease, adj, ckpt, max_paths=MAX_PATHS):
    """Fallback: exact 3-hop paths top1 - X - Y - disease, paths through
    genes shown first."""
    mid_d = {p for p, _, _ in adj.get(disease, [])}
    paths = []
    for X, r1, f1 in adj.get(top1, []):
        if X in (top1, disease):
            continue
        for Y, r2, f2 in adj.get(X, []):
            if Y in mid_d and Y not in (top1, disease, X):
                r3, f3 = next((r, f) for p, r, f in adj[disease] if p == Y)
                paths.append((X, r1, f1, Y, r2, f2, r3, f3))
    paths.sort(key=lambda p: (0 if is_gene_node(p[0], ckpt) else 1,
                              0 if is_gene_node(p[3], ckpt) else 1,
                              p[0], p[3]))
    return paths[:max_paths]


def chain_line(nodes, hops, ckpt):
    """One readable line: n0 --rel--> n1 <--rel-- n2 ... (direction-aware)."""
    out = entity_str(nodes[0], ckpt)
    for i, (rel, fwd) in enumerate(hops):
        rels = rel_str(rel, ckpt)
        out += (f"  --{rels}-->  " if fwd else f"  <--{rels}--  ") \
            + entity_str(nodes[i + 1], ckpt)
    return out


def rank_all_drugs(ckpt, z, f_c, disease_node):
    """Score ALL Compound:: candidates for one disease (unfiltered pool,
    higher = better). Returns (candidate node ids, scores) sorted desc."""
    cands = ckpt["compound_candidate_ids"]
    with torch.no_grad():
        hd = z[disease_node]
        scores = (f_c[cands] * hd).sum(dim=1)
    order = torch.argsort(scores, descending=True)
    return cands[order], scores[order]


def pick_sample_diseases(ckpt, z, f_c):
    """5 menu entries: best-ranked held-out test cases, 3 LOW + 2 HIGH."""
    test = ckpt["test_triples"]
    d2g = ckpt["disease_node_to_group"]
    best = {}  # disease -> (rank, compound)
    for i in range(len(test)):
        c, d = int(test[i, 0]), int(test[i, 1])
        cands, scores = rank_all_drugs(ckpt, z, f_c, d)
        rank = int((cands == c).nonzero().flatten()[0]) + 1
        if d not in best or rank < best[d][0]:
            best[d] = (rank, c)
    picks = []
    for tier, n in [("LOW", 3), ("HIGH", 2)]:
        ranked = sorted(((rk, d) for d, (rk, _) in best.items()
                         if d2g.get(d) == tier))
        picks.extend((tier, d, rk, best[d][1]) for rk, d in ranked[:n])
    return picks


def show_case(idx, tier, disease, heldout_rank, heldout_compound,
              ckpt, z, f_c, known, adj):
    d_str = entity_str(disease, ckpt)
    n_cand = len(ckpt["compound_candidate_ids"])
    pct = 100.0 * heldout_rank / n_cand
    n_known = sum(1 for (c, d) in known["train"] | known["val"] | known["test"]
                  if d == disease)
    print("\n" + "=" * 70)
    print(f"CASE {idx} | {d_str}")
    print(f"  information tier: {tier} | known treatments in DRKG: {n_known}")
    print(f"  held-out TEST treatment: {entity_str(heldout_compound, ckpt)} "
          f"- model rank #{heldout_rank} of {n_cand:,} candidates "
          f"(top {pct:.1f}%, unfiltered pool)")

    cands, scores = rank_all_drugs(ckpt, z, f_c, disease)
    train_known = {c for (c, d) in known["train"] if d == disease}
    val_known = {c for (c, d) in known["val"] if d == disease}
    test_truth = {c for (c, d) in known["test"] if d == disease}

    rows = []
    for pos in range(TOP_K):
        c = int(cands[pos])
        tag = "NEW PREDICTION"
        if c in test_truth:
            tag = "HELD-OUT TEST TRUTH"
        elif c in val_known:
            tag = "known (val)"
        elif c in train_known:
            tag = "known (train)"
        rows.append({"rank": pos + 1,
                     "drug": entity_str(c, ckpt),
                     "score": round(float(scores[pos]), 4),
                     "status": tag})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 100)
    print("\nTop 5 predicted drugs:")
    print(df.to_string(index=False))

    top1 = int(cands[0])
    top1_str = entity_str(top1, ckpt)
    print(f"\nSupporting graph paths in the training graph:")

    # anchor scan: highest-ranked candidate with graph evidence.
    # Prefer 2-hop (mechanism) paths; remember the first 3-hop candidate as
    # a fallback while scanning for a 2-hop one.
    anchor_pos, anchor, kind = None, None, None
    limit = min(100, len(cands))
    for pos in range(limit):
        c = int(cands[pos])
        p2, _ = two_hop_paths(c, disease, adj, ckpt, max_paths=1)
        if p2:
            anchor_pos, anchor, kind = pos, c, "2"
            break
        if kind is None:
            p3 = three_hop_paths(c, disease, adj, ckpt, max_paths=1)
            if p3:
                anchor_pos, anchor, kind = pos, c, "3"

    if anchor_pos is None:
        print(f"  Top-1 {top1_str}: no graph path to the disease, and no "
              "graph-connected prediction within the top "
              f"{limit} (text-driven zero-shot predictions dominate).")
        return

    if anchor_pos == 0:
        print(f"  Top-1 {top1_str} is graph-connected:")
    else:
        direct = [(r, f) for p, r, f in adj.get(disease, []) if p == top1]
        if direct:
            print(f"  Top-1 {top1_str}: direct training edge "
                  f"({rel_str(direct[0][0], ckpt)}) - a KNOWN treatment.")
        else:
            print(f"  Top-1 {top1_str}: no graph path to the disease "
                  "(text-driven zero-shot prediction).")
        print(f"  Highest graph-connected prediction: "
              f"{entity_str(anchor, ckpt)} (rank #{anchor_pos + 1}):")

    if kind == "2":
        paths2, n_all2 = two_hop_paths(anchor, disease, adj, ckpt)
        for X, r1, f1, r2, f2 in paths2:
            print(f"  2 hops: {chain_line([anchor, X, disease],
                                           [(r1, f1), (r2, f2)], ckpt)}")
        if n_all2 > len(paths2):
            print(f"  ... ({n_all2} two-hop paths exist; "
                  f"showing {len(paths2)})")
    else:
        print("  (no 2-hop path from this candidate; showing 3-hop evidence)")
        paths3 = three_hop_paths(anchor, disease, adj, ckpt)
        for X, r1, f1, Y, r2, f2, r3, f3 in paths3:
            print(f"  3 hops: {chain_line([anchor, X, Y, disease],
                                           [(r1, f1), (r2, f2), (r3, f3)],
                                           ckpt)}")


def main():
    ckpt, model, z, f_c, known = load_everything()
    adj = build_training_adjacency(ckpt)
    print("Training-graph adjacency ready "
          f"({len(ckpt['edge_index'][0]):,} edges, undirected for path "
          "explanations).")

    section("16-LIVE: SAMPLE CASES (best-ranked held-out test diseases)")
    picks = pick_sample_diseases(ckpt, z, f_c)
    for i, (tier, d, rk, c) in enumerate(picks, 1):
        pct = 100.0 * rk / len(ckpt["compound_candidate_ids"])
        print(f"  [{i}] {tier:<6} {entity_str(d, ckpt):<32} "
              f"held-out truth rank #{rk} (top {pct:.1f}%)")

    while True:
        print("\n" + "-" * 70)
        choice = input("Select a disease [1-5] (q to quit): ").strip().lower()
        if choice in ("q", "quit", "exit"):
            print("Bye!")
            return
        if not choice.isdigit() or not (1 <= int(choice) <= len(picks)):
            print("Please type 1-5 or q.")
            continue
        tier, d, rk, c = picks[int(choice) - 1]
        try:
            show_case(int(choice), tier, d, rk, c, ckpt, z, f_c,
                      known, adj)
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # keep the demo alive on surprises
            print(f"  [error] {exc!r}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBye!")
