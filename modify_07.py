import os

# Read the file
with open('07_evaluation.py', 'r') as f:
    content = open('07_evaluation.py', 'r').read()

# New function to add
new_function = """

# ============================================================
# SPARSITY STRESS TEST
# ============================================================

def sparsity_stress_test(disease_tier='HIGH', fracs=[0.25, 0.5, 0.75, 0.90], 
                         n_diseases=10, seed=42):
    '''
    Systematically remove edges from tier diseases and measure MRR degradation.
    Controls for disease type by comparing same disease at different densities.
    
    Returns: pd.DataFrame with results
    '''
    import numpy as np
    import torch
    from copy import deepcopy
    import pandas as pd
    
    from evaluation import load_resources, get_disease_entity_id, get_top5_predictions
    from kg_common import evaluate_stratified
    
    print(f'\n=== Sparsity Stress Test ===')
    print(f'Tier: {disease_tier}, Diseases: {n_diseases}, Fracs: {fracs}')
    
    resources = load_resources()
    disease_to_group = resources['disease_to_group']
    
    # Get diseases of specified tier
    diseases = [d for d, t in disease_to_group.items() if t == disease_tier][:n_diseases]
    
    print(f'Found {len(diseases)} diseases in tier {disease_tier}')
    
    all_results = []
    
    for idx, disease_str in enumerate(diseases, 1):
        disease_id = get_disease_entity_id(disease_str, resources['entity2id'])
        if disease_id is None:
            print(f'  {idx}/{n_diseases}: SKIP - disease not found')
            continue
        
        # Get original MRR with full graph
        try:
            original_result = evaluate_stratified(
                lambda did=disease_id: get_top5_predictions(did, resources),
                resources['test_triples'],
                resources['disease_to_group'],
                resources['compound_candidate_ids'],
                resources['known_true_pairs']
            )
            original_mrr = float(original_result_result['mrr'])
            n_test = original_result_result.get('n_test', 0)
        except Exception as e:
            print(f'  {idx}/{n_diseases}: Error getting original MRR: {e}')
            original_mrr = None
            n_test = 0
        
        if original_mrr is None:
            continue
        
        print(f'  {idx}/{n_diseases}: {disease_str[:30]}... MRR={original_mrr:.4f}')
        
        for frac in fracs:
            # Drop edges touching the disease (non-target edges)
            edge_index = torch.deepcopy(resources['edge_index'])
            edge_type = torch.deepcopy(resources['edge_type'])
            
            # Identify edges touching the disease
            touch = ((edge_index[0] == disease_id) | (edge_index[1] == disease_id))
            n_touching = touch.sum().item()
            
            if n_touching == 0:
                print(f'    frac={frac:.0%}: No touching edges, skipping')
                all_results.append({
                    'disease': disease_str,
                    'tier': disease_tier,
                    'frac_removed': frac,
                    'original_mrr': original_mrr,
                    'stress_mrr': original_mrr,
                    'mrr_drop': 0.0,
                    'n_test': n_test
                })
                continue
            
            # Randomly drop fraction of touching edges
            g = torch.Generator().manual_seed(seed + idx * 10 + int(frac * 100))
            drop_mask = touch & (torch.rand(len(touch), generator=g) < frac)
            keep_mask = ~drop_mask
            
            adj_edge_index = edge_index[:, keep_mask]
            adj_edge_type = edge_type[keep_mask]
            
            # Temporarily swap edges in resources
            orig_index = resources['edge_index'].clone()
            orig_type = resources['edge_type'].clone()
            resources['edge_index'] = adj_edge_index
            resources['edge_type'] = adj_edge_type
            
            try:
                # Evaluate with reduced graph
                stress_result = evaluate_stratified(
                    lambda did=disease_id: get_top5_predictions(disease_id, resources),
                    resources['test_triples'],
                    resources['disease_to_group'],
                    resources['compound_candidate_ids'],
                    resources['known_true_pairs']
                )
                stress_mrr = float(stress_result['mrr'])
                mrr_drop = original_mrr - stress_mrr
                
                print(f'    frac={frac:.0%}: MRR={stress_mrr:.4f} (drop={mrr_drop:.4f}), '
                      f'edges={keep_mask.sum().item()}/{len(keep_mask)}')
                
            except Exception as e:
                stress_mrr = None
                mrr_drop = None
                print(f'    frac={frac:.0%}: ERROR - {str(e)[:60]}')
            finally:
                # CRITICAL: Always restore original edges
                resources['edge_index'] = orig_index
                resources['edge_type'] = orig_type
            
            all_results.append({
                'disease': disease_str,
                'tier': disease_tier,
                'frac_removed': frac,
                'original_mrr': original_mrr,
                'stress_mrr': stress_mrr,
                'mrr_drop': mrr_drop,
                'n_test': n_test
            })
    
    return pd.DataFrame(all_results)
"""

with open('07_evaluation.py', 'a') as f:
    f.write(new_function)

print('✅ Done')
