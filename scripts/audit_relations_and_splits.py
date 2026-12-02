"""
scripts/audit_relations_and_splits.py

Audits relation types in DRKG (therapeutic vs non-therapeutic), verifies
leak-free train/val/test splits, and inspects LOW/MEDIUM/HIGH sparsity tiers.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from collections import Counter
import torch
from kg_common import load_splits

def audit():
    ckpt = load_splits()
    id2rel = ckpt['id2relation']
    subrel2global = ckpt['subrel2global']
    gnn_et = ckpt['gnn_edge_type']
    full_et = ckpt['edge_type']

    print("=" * 70)
    print("STEP 1: AUDIT OF RELATIONS, SPLITS, AND TIERS")
    print("=" * 70)
    print(f"Total global relations: {len(id2rel)}")
    print(f"Total GNN subrelations: {len(subrel2global)}")
    print(f"Total edges in full graph: {len(full_et):,}")
    print(f"Total edges in GNN subgraph: {len(gnn_et):,}")

    treats_local_rel = ckpt['treats_local_rel']
    treats_global_name = subrel2global[treats_local_rel]
    print(f"\nPrimary Treatment Relation (Local Rel {treats_local_rel}):")
    print(f"  -> {treats_global_name}")
    print(f"Config treats_relation: {ckpt['config'].get('treats_relation')}")
    print(f"Config treats_like_family: {ckpt['config'].get('treats_like_family')}")

    # Detailed relation categorization
    treatment_rels = []
    target_rels = []
    disease_gene_rels = []
    gene_gene_rels = []
    side_effect_rels = []
    pathway_rels = []
    other_rels = []

    for rel_id, rel_name in sorted(id2rel.items()):
        r = rel_name.lower()
        if 'treats::' in r or 'ctd::' in r or 'pr::compound:disease' in r or 't::compound:disease' in r:
            treatment_rels.append((rel_id, rel_name))
        elif 'compound:gene' in r or 'gene:compound' in r:
            target_rels.append((rel_id, rel_name))
        elif 'disease:gene' in r or 'gene:disease' in r:
            disease_gene_rels.append((rel_id, rel_name))
        elif 'gene:gene' in r:
            gene_gene_rels.append((rel_id, rel_name))
        elif 'compound:compound' in r or 'side effect' in r or 'sa::' in r or 'ccse' in r:
            side_effect_rels.append((rel_id, rel_name))
        elif 'pathway' in r or 'biological process' in r or 'molecular function' in r:
            pathway_rels.append((rel_id, rel_name))
        else:
            other_rels.append((rel_id, rel_name))

    print("\nRelation Category Breakdown:")
    print(f"  1. Therapeutic / Treatment relations:    {len(treatment_rels)}")
    for rid, rname in treatment_rels:
        print(f"     - [{rid}] {rname}")
    print(f"  2. Drug-Target / Compound-Gene:          {len(target_rels)}")
    print(f"  3. Disease-Gene associations:            {len(disease_gene_rels)}")
    print(f"  4. Gene-Gene interactions & pathways:    {len(gene_gene_rels)}")
    print(f"  5. Drug-Drug Interaction & Side Effects: {len(side_effect_rels)}")
    print(f"  6. Biological Pathways & Functions:      {len(pathway_rels)}")
    print(f"  7. Other (Anatomy, Symptoms, ATC):       {len(other_rels)}")

    print("\n" + "-" * 70)
    print("SPLITS & LEAKAGE SCREENING VERIFICATION")
    print("-" * 70)
    train_triples = ckpt['train_triples']
    val_triples = ckpt['val_triples']
    test_triples = ckpt['test_triples']
    print(f"Train triples: {len(train_triples):,}")
    print(f"Val triples:   {len(val_triples):,}")
    print(f"Test triples:  {len(test_triples):,}")
    print(f"Total candidate compounds: {len(ckpt['compound_candidate_ids']):,}")

    train_set = set(map(tuple, train_triples.tolist()))
    val_set = set(map(tuple, val_triples.tolist()))
    test_set = set(map(tuple, test_triples.tolist()))

    assert len(train_set & val_set) == 0, "DATA LEAKAGE: train & val overlap!"
    assert len(train_set & test_set) == 0, "DATA LEAKAGE: train & test overlap!"
    assert len(val_set & test_set) == 0, "DATA LEAKAGE: val & test overlap!"
    print("Leakage verification: TRUE (zero overlap between train, val, and test splits).")

    print("\n" + "-" * 70)
    print("SPARSITY TIERS AUDIT (LOW / MEDIUM / HIGH)")
    print("-" * 70)
    d_to_group = ckpt['disease_to_group']
    d_node_to_group = ckpt['disease_node_to_group']
    tier_counts = Counter(d_to_group.values())
    print(f"Disease count across cohorts: {len(d_to_group)}")
    for tier, count in sorted(tier_counts.items()):
        print(f"  Tier {tier:>6}: {count} diseases")

    test_d_nodes = test_triples[:, 1].tolist()
    test_tier_support = Counter([d_node_to_group[d] for d in test_d_nodes])
    val_d_nodes = val_triples[:, 1].tolist()
    val_tier_support = Counter([d_node_to_group[d] for d in val_d_nodes])
    print("\nTest split support by tier:")
    for tier in ['LOW', 'MEDIUM', 'HIGH']:
        print(f"  {tier:>6}: {test_tier_support[tier]} triples")

    print("\nVal split support by tier:")
    for tier in ['LOW', 'MEDIUM', 'HIGH']:
        print(f"  {tier:>6}: {val_tier_support[tier]} triples")

    print("=" * 70)
    print("AUDIT COMPLETE: All splits clean and confirmed.")
    print("=" * 70)

if __name__ == '__main__':
    audit()
