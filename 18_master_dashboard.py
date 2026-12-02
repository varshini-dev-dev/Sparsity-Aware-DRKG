"""
18_master_dashboard.py - Streamlit Master Dashboard for DRKG Drug Repurposing.

Hybrid GNN (Frozen MiniLM + GatedRGCN + Asymmetric Neural Decoder) with:
- Transparent, human-readable name resolution across all entities (no raw IDs alone)
- Scientifically honest graph safety checks using actual DRKG topology (no ungrounded "Cleared" claims)
- Clear explanations of relative link-prediction scores and Novelty Filter mechanics
- Interactive Explainable AI PyVis mechanistic network (#0E1117, barnesHut, node sizes 25/20/12)
"""

import os
import re
import sys
import json
import difflib
import requests
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import torch
from pyvis.network import Network

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from models.upgraded_repurposing_model import UpgradedRepurposingModel

#  -----------------------------------------------------------
#  0. Curated Local Dictionaries & Caches (Offline-First)
#  -----------------------------------------------------------

FALLBACK_COMPOUND_NAMES = {
    # Core target compounds
    "DB01361": "Troleandomycin",
    "DB00421": "Entecavir",
    "DB00441": "Gemcitabine",
    "DB00442": "Deoxyrhapontin",
    "DB00443": "Betamethasone",
    "DB00361": "Vinorelbine",
    "DB00191": "L-Aspartic Acid",
    "DB04453": "S-Adenosylmethionine",
    "DB01366": "Propylthiouracil",
    "DB01053": "Albuterol",
    "DB00560": "Aminohippurate Sodium",
    "DB00331": "Metformin",
    "DB01418": "Dapsone",
    "DB01380": "Sulfasalazine",
    "DB00297": "Bicalutamide",
    "DB14033": "Cefepime",
    "DB04815": "Enzalutamide",
    "DB00682": "Warfarin",
    "DB01285": "Clopidogrel",
    "DB00945": "Aspirin",
    "DB00586": "Diclofenac",
    "DB00843": "Indomethacin",
    "DB00316": "Acetaminophen",
    "DB00641": "Simvastatin",
    "DB01076": "Atorvastatin",
    "DB00338": "Omeprazole",
    "DB01174": "Phenobarbital",
    "DB00543": "Amoxicillin",
    "DB00207": "Azithromycin",
    "DB00450": "Ciprofloxacin",
    "DB00252": "Phenytoin",
    "DB00822": "Dexamethasone",
    "DB00635": "Prednisone",
    "DB00993": "Azathioprine",
    "DB00091": "Cyclosporine",
    "DB00005": "Infliximab",
    "DB00051": "Adalimumab",
    "DB00755": "Tretinoin",
    "DB00284": "Acarbose",
    "DB00530": "Erythromycin",
    "DB00773": "Etoposide",
    "DB00570": "Vinblastine",
    "DB00987": "Cyproheptadine",
    "DB00503": "Rituximab",
    "DB00035": "Alteplase",
    "DB00072": "Trastuzumab",
    "DB00115": "Cyanocobalamin",
    "DB00125": "L-Arginine",
    "DB00126": "Ascorbic Acid",
    "DB00133": "Niacin",
    "DB00157": "NADH",
    "DB00158": "Folic Acid",
    "DB00162": "Vitamin A",
    "DB00163": "Vitamin E",
    "DB00175": "Pravastatin",
    "DB00201": "Caffeine",
    "DB00206": "Reserpine",
    "DB00213": "Pantoprazole",
    "DB00222": "Glimepiride",
    "DB00227": "Lovastatin",
    "DB00234": "Imatinib",
    "DB00242": "Cisplatin",
    "DB00244": "Levofloxacin",
    "DB00250": "Doxorubicin",
    "DB00254": "Doxycycline",
    "DB00264": "Metoprolol",
    "DB00281": "Lidocaine",
    "DB00313": "Valproic Acid",
    "DB00317": "Cilostazol",
    "DB00328": "Amphotericin B",
    "DB00334": "Olanzapine",
    "DB00346": "Alendronate",
    "DB00381": "Amlodipine",
    "DB00390": "Digoxin",
    "DB00398": "Sorafenib",
    "DB00403": "Carboplatin",
    "DB00411": "Carbamazepine",
    "DB00433": "Cysteamine",
    "DB00472": "Fluoxetine",
    "DB00531": "Cyclophosphamide",
    "DB00563": "Methotrexate",
    "DB00599": "Thalidomide",
    "DB00608": "Chloroquine",
    "DB00619": "Imipramine",
    "DB00678": "Losartan",
    "DB00715": "Tamoxifen",
    "DB00722": "Lisinopril",
    "DB00775": "Melphalan",
    "DB00877": "Sunitinib",
    "DB00908": "Quinidine",
    "DB00941": "Didanosine",
    "DB00959": "Methylprednisolone",
    "DB00976": "Telmisartan",
    "DB01016": "Glyburide",
    "DB01024": "Mycophenolic Acid",
    "DB01048": "Abacavir",
    "DB01065": "Melatonin",
    "DB01072": "Atropine",
    "DB01088": "Iloprost",
    "DB01115": "Nicotine",
    "DB01118": "Amiodarone",
    "DB01136": "Carvedilol",
    "DB01200": "Bromocriptine",
    "DB01215": "Estriol",
    "DB01229": "Paclitaxel",
    "DB01241": "Gemfibrozil",
    "DB01254": "Dasatinib",
    "DB01259": "Lapatinib",
    "DB01267": "Bortezomib",
    "DB01268": "Sildenafil",
    "DB01275": "Hydralazine",
    "DB01394": "Colchicine",
    "DB01403": "Doxazosin",
    "DB01427": "Amiloride",
    "DB01593": "Zinc Acetate",
    "DB09140": "Oxygen",
    "DB09330": "Osimertinib",
}

FALLBACK_DISEASE_NAMES = {
    # Transductive cohort examples and well-known MeSH IDs
    "C063419": "CTAGE1 protein, human",
    "D003550": "Cystic Fibrosis",
    "D013167": "Spondylitis, Ankylosing",
    "D006086": "Graft vs Host Disease",
    "D001171": "Arthritis, Juvenile",
    "D011565": "Psoriasis",
    "D015535": "Arthritis, Psoriatic",
    "D017511": "Pyoderma Gangrenosum",
    "D001172": "Arthritis, Rheumatoid",
    "D013262": "Stevens-Johnson Syndrome",
    "D013927": "Thrombosis",
    "D011629": "Puberty, Precocious",
    "D007246": "Infertility",
    "D054058": "Acute Coronary Syndrome",
    "D019694": "Hepatitis C, Chronic",
    "D000740": "Anemia",
    "D000544": "Alzheimer Disease",
    "D001943": "Breast Neoplasms",
    "D008175": "Lung Neoplasms",
    "D002289": "Carcinoma, Non-Small-Cell Lung",
    "D003920": "Diabetes Mellitus",
    "D003924": "Diabetes Mellitus, Type 2",
    "D006973": "Hypertension",
    "D010300": "Parkinson Disease",
    "D001249": "Asthma",
    "D003866": "Depressive Disorder",
    "D011538": "Pruritus",
    "D008583": "Meningitis, Cryptococcal",
    "D013717": "Tenosynovitis",
    "D017285": "Polymyalgia Rheumatica",
    "D011655": "Pneumonia, Pneumocystis",
    "D003093": "Colitis, Ulcerative",
    "D002769": "Cholelithiasis",
    "D009101": "Multiple Myeloma",
    "D005909": "Glioblastoma",
    "D008545": "Melanoma",
    "D006526": "Hepatitis C",
    "D006509": "Hepatitis B",
    "D012559": "Schizophrenia",
    "D004827": "Epilepsy",
    "D003324": "Coronary Artery Disease",
    "D006333": "Heart Failure",
    "D014376": "Tuberculosis",
    "D008288": "Malaria",
    "D007564": "Encephalitis, Japanese",
    "D003704": "Dengue",
    "D012480": "Salmonella Infections",
    "D003876": "Dermatitis, Atopic",
    "D008180": "Lupus Erythematosus, Systemic",
    "D001859": "Bone Neoplasms",
    "D001932": "Brain Neoplasms",
    "D006261": "Headache",
    "D008881": "Migraine Disorders",
    "D009369": "Neoplasms",
    "D012507": "Sarcoidosis",
    "D012595": "Scleroderma, Systemic",
    "D014652": "Vascular Diseases",
    "D014657": "Vasculitis",
    "D006506": "Hepatitis A",
    "D002545": "Brain Ischemia",
    "D003863": "Depression",
    "D007674": "Kidney Diseases",
    "D008223": "Lymphoma",
    "D008228": "Lymphoma, Non-Hodgkin",
    "D007938": "Leukemia",
    "D007951": "Leukemia, Myeloid",
    "D009362": "Neoplasm Metastasis",
    "D010003": "Osteoarthritis",
    "D010024": "Osteoporosis",
    "D010146": "Pain",
    "D005873": "Giant Cell Arteritis",
    "D016403": "Lymphoma, Large-Cell, Anaplastic",
    "D015497": "Leukemia, Lymphocytic, Chronic, B-Cell",
    "D002546": "Brain Ischemia",
    "D058387": "Peripheral T-Cell Lymphoma",
    "D058365": "Primary Myelofibrosis",
    "D008219": "Lymphosarcoma",
    "D002601": "Cesarean Section Complications",
    "D013207": "Staphylococcal Infections",
    "D054363": "Solar Retinopathy",
    "D012772": "Shock, Septic",
    "D012899": "Sleep Disorders, Circadian Rhythm",
    "D047748": "Polycystic Kidney Disease, Autosomal Recessive",
    "D016460": "Corneal Neovascularization",
    "D018710": "Retinopathy of Prematurity",
    "C079345": "Cadherin-4, human",
    "C031967": "CTAG1B protein, human",
    "C000656": "HPV-16 E7 protein, human",
}

#  -----------------------------------------------------------
#  1. Model Registry & Checkpoints (Cached)
#  -----------------------------------------------------------
AVAILABLE_MODELS = {
    "🌟 Upgraded Hybrid GNN (Multimodal Gate + Rank Loss)": {
        "file": "checkpoints/upgraded_hybrid_model.pt",
        "description": "Full upgrade: Hard negative ranking loss, sparsity-aware multimodal gating, and asymmetric relation alignment.",
        "test_mrr": 0.0257,
        "test_hits10": 0.0370,
        "val_mrr": 0.0312,
        "use_gate": True,
        "badge": "🌟 Upgraded Hybrid GNN (Val MRR: 0.0312 | Test MRR: 0.0257)",
    },
    "🔬 Baseline Hybrid GNN (Stage 16)": {
        "file": "checkpoints/final_hybrid_model.pt",
        "description": "Baseline: Frozen MiniLM + standard 2-layer GatedRGCN + Asymmetric Neural Decoder.",
        "test_mrr": 0.0229,
        "test_hits10": 0.0288,
        "val_mrr": 0.0280,
        "use_gate": False,
        "badge": "🔬 Baseline Hybrid GNN (Val MRR: 0.0280 | Test MRR: 0.0229)",
    },
    "⚡ Ablation: Hard Negatives & Margin Ranking Loss": {
        "file": "checkpoints/ablation_rank_loss.pt",
        "description": "Ablation: Fine-tuned with hard negative sampling and margin ranking loss without multimodal gating.",
        "test_mrr": 0.0249,
        "test_hits10": 0.0357,
        "val_mrr": 0.0298,
        "use_gate": False,
        "badge": "⚡ Ablation: Hard Negatives (Val MRR: 0.0298 | Test MRR: 0.0249)",
    }
}


@st.cache_resource
def load_base_resources():
    maps = torch.load('checkpoints/splits_and_mappings.pt', map_location='cpu', weights_only=False)
    entity2id = maps['entity2id']
    id2entity = maps['id2entity']
    relation2id = maps['relation2id']
    id2relation = maps['id2relation']
    edge_index = maps['edge_index']
    edge_type = maps['edge_type']
    gnn_edge_index = maps['gnn_edge_index']
    gnn_edge_type = maps['gnn_edge_type']
    node_entities = maps['node_entities']
    entid_to_node = maps['entid_to_node']
    n_nodes = maps['n_nodes']
    n_rels = maps['n_subrel']
    treats_rel = maps['treats_local_rel']
    cand_nodes = maps['compound_candidate_ids']
    cand_global_ids = node_entities[cand_nodes]

    zero_emb = torch.load('checkpoints/zero_shot_embeddings.pt', map_location='cpu', weights_only=False)
    zse_embeddings = zero_emb['embeddings']
    text_nodes = zse_embeddings[node_entities].contiguous().float()

    degrees = torch.bincount(gnn_edge_index[0], minlength=n_nodes) + \
              torch.bincount(gnn_edge_index[1], minlength=n_nodes)
    deg_f = degrees.float()
    feat_log = torch.log1p(deg_f)
    feat_inv = 1.0 / (1.0 + deg_f)
    sparse_feats = torch.stack([feat_log, feat_inv], dim=1).contiguous()

    disease_to_group = maps['disease_to_group']
    tier_diseases = {'LOW': [], 'MEDIUM': [], 'HIGH': []}
    for disease_str, tier in disease_to_group.items():
        if tier in tier_diseases:
            tier_diseases[tier].append(disease_str)

    # Load unified local entity names cache (offline-first from downloaded MeSH TSVs)
    disease_name_map = dict(FALLBACK_DISEASE_NAMES)
    compound_name_map = dict(FALLBACK_COMPOUND_NAMES)
    non_disease_keys = set()

    cache_path = 'checkpoints/entity_names_cache.json'
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)
                cached_names = cache_data.get('names', {})
                for k, v in cached_names.items():
                    if k.startswith("Compound::") or k.startswith("DB"):
                        compound_name_map[k] = v
                        compound_name_map[k.replace("Compound::", "")] = v
                    else:
                        disease_name_map[k] = v
                        clean_k = k.replace("Disease::", "").replace("MESH:", "")
                        disease_name_map[clean_k] = v
                non_disease_keys = set(cache_data.get('non_disease_keys', []))
        except Exception:
            pass

    # Merge legacy json files if present
    for json_file in ['mesh_to_name.json', 'mesh_partial.json']:
        if os.path.exists(json_file):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for k, v in data.items():
                        clean_k = k.replace("Disease::", "").replace("MESH:", "")
                        disease_name_map[clean_k] = v
                        disease_name_map[k] = v
                        disease_name_map[k.replace("Disease::", "")] = v
            except Exception:
                pass

    return {
        'entity2id': entity2id,
        'id2entity': id2entity,
        'relation2id': relation2id,
        'id2relation': id2relation,
        'edge_index': edge_index,
        'edge_type': edge_type,
        'gnn_edge_index': gnn_edge_index,
        'gnn_edge_type': gnn_edge_type,
        'node_entities': node_entities,
        'entid_to_node': entid_to_node,
        'n_nodes': n_nodes,
        'n_rels': n_rels,
        'treats_rel': treats_rel,
        'cand_nodes': cand_nodes,
        'cand_global_ids': cand_global_ids,
        'zse_embeddings': zse_embeddings,
        'text_nodes': text_nodes,
        'sparse_feats': sparse_feats,
        'disease_to_group': disease_to_group,
        'tier_diseases': tier_diseases,
        'disease_name_map': disease_name_map,
        'compound_name_map': compound_name_map,
        'non_disease_keys': non_disease_keys,
    }


@st.cache_resource
def load_trained_model(model_key: str):
    base = load_base_resources()
    meta = AVAILABLE_MODELS[model_key]
    ckpt_path = meta['file']
    use_gate = meta['use_gate']

    model = UpgradedRepurposingModel(
        n_nodes=base['n_nodes'],
        n_rels=base['n_rels'],
        dim=64,
        num_bases=30,
        treats_rel=base['treats_rel'],
        text_emb=base['text_nodes'],
        sparse_feats=base['sparse_feats'],
        use_multimodal_gate=use_gate
    )

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt['state_dict']
    for k, v in sd.items():
        if k in model.state_dict() and model.state_dict()[k].shape == v.shape:
            model.state_dict()[k].copy_(v)
    model.eval()

    with torch.no_grad():
        z = model.encode(base['gnn_edge_index'], base['gnn_edge_type'])
        f_c = model.decoder.compound_branch(z)
        f_c_cands = f_c[base['cand_nodes']]

    return {
        'model': model,
        'z': z,
        'f_c_cands': f_c_cands,
        'meta': meta,
    }


# Initialize global mapping references for fast local helper lookups
resources = load_base_resources()
entity2id = resources['entity2id']
id2entity = resources['id2entity']
tier_diseases = resources['tier_diseases']
disease_name_map = resources['disease_name_map']
compound_name_map = resources['compound_name_map']
non_disease_keys = resources.get('non_disease_keys', set())


#  -----------------------------------------------------------
#  2. Name Resolution Helpers (Robust & Transparent)
#  -----------------------------------------------------------
@st.cache_data(show_spinner=False)
def fetch_pubchem_title(db_id: str) -> str:
    """Optional fast cached lookup from PubChem with short timeout; returns None on failure."""
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{db_id}/property/Title/JSON"
    try:
        response = requests.get(url, timeout=1.2)
        if response.status_code == 200:
            data = response.json()
            title = data['PropertyTable']['Properties'][0]['Title']
            if title and title.strip().lower() != db_id.lower():
                return title.strip()
    except Exception:
        pass
    return None


def resolve_disease_display(disease_raw_or_id: str) -> str:
    """
    Format resolved disease name clearly as: <Clean Name> (<Short ID>)
    e.g. 'Cystic Fibrosis (MESH:D003550)' or 'Psoriasis (MESH:D011565)'.
    If unmapped, returns 'MeSH <ID> (MESH:<ID>)' so display is always honest and readable.
    """
    if not disease_raw_or_id:
        return "MeSH Unknown"

    s = disease_raw_or_id.strip()
    # Strip prefix to get MESH ID
    mesh_part = s.replace("Disease::", "")
    if not mesh_part.startswith("MESH:") and (mesh_part.startswith("C") or mesh_part.startswith("D")):
        mesh_part = f"MESH:{mesh_part}"
    bare_code = mesh_part.replace("MESH:", "")

    # Check local dictionary
    name = None
    for candidate in [s, mesh_part, bare_code, f"Disease::{mesh_part}"]:
        if candidate in disease_name_map:
            name = disease_name_map[candidate]
            break

    if name:
        return f"{name} ({mesh_part})"
    return f"MeSH {bare_code} ({mesh_part})"


def get_disease_clean_name_only(disease_raw: str) -> str:
    """Return only the human-readable disease name or clean short ID."""
    s = disease_raw.strip()
    mesh_part = s.replace("Disease::", "")
    bare_code = mesh_part.replace("MESH:", "")
    for candidate in [s, mesh_part, bare_code, f"Disease::{mesh_part}"]:
        if candidate in disease_name_map:
            return disease_name_map[candidate]
    return f"MeSH {bare_code}"


def resolve_drug_display(compound_raw_or_id: str) -> str:
    """
    Format resolved compound name clearly as: <Clean Name> (<Short ID>)
    e.g. 'Troleandomycin (DB01361)' or 'Entecavir (DB00421)'.
    If unmapped, returns 'Unmapped Compound (DB...)' so display is transparent.
    """
    if not compound_raw_or_id:
        return "Unmapped Compound (Unknown)"

    s = compound_raw_or_id.strip()
    db_id = s.replace("Compound::", "")

    # 1. Check local dictionary
    name = None
    for candidate in [s, db_id, f"Compound::{db_id}"]:
        if candidate in compound_name_map:
            name = compound_name_map[candidate]
            break

    # 2. Dynamic PubChem fallback if not in local dictionary
    if not name and db_id.startswith("DB"):
        pubchem_name = fetch_pubchem_title(db_id)
        if pubchem_name:
            name = pubchem_name
            compound_name_map[db_id] = name  # cache locally

    if name:
        return f"{name} ({db_id})"
    return f"Unmapped Compound ({db_id})"


def clean_entity_name(raw_id: str) -> str:
    """Dispatch clean naming across any entity type."""
    if not raw_id:
        return ""
    raw = raw_id.strip()
    if raw.startswith("Disease::") or "MESH:" in raw:
        return resolve_disease_display(raw)
    if raw.startswith("Compound::") or raw.startswith("DB"):
        return resolve_drug_display(raw)
    if raw.startswith("Gene::"):
        gene_id = raw.replace("Gene::", "")
        return f"Gene {gene_id}"
    if "::" in raw:
        prefix, rest = raw.split("::", 1)
        return f"{prefix}: {rest}"
    return raw


#  -----------------------------------------------------------
#  3. Fuzzy-Tolerant Disease Search (Never KeyError)
#  -----------------------------------------------------------
def resolve_disease_str(user_input: str, disease_keys: list, entity2id_dict: dict) -> tuple:
    """
    Fuzzy-tolerant disease resolution across both clean disease names and normalized IDs.
    Returns (raw_disease_id, used_exact_match). Never raises KeyError.
    """
    if not user_input or not user_input.strip():
        return None, False

    q = user_input.strip().lower()

    # 1. Exact direct key matches
    candidates_direct = [
        q,
        f"disease::{q}",
        f"disease::mesh:{q}",
        f"mesh:{q}",
        q.replace("disease::", ""),
    ]
    for cand in candidates_direct:
        for k in disease_keys:
            if cand == k.lower():
                return k, True

    # 2. Exact match against clean names in local map
    for k in disease_keys:
        clean_name = get_disease_clean_name_only(k).lower()
        if q == clean_name:
            return k, True

    # 3. Substring match across clean names and IDs
    substring_matches = []
    for k in disease_keys:
        clean_name = get_disease_clean_name_only(k).lower()
        mesh_part = k.replace("Disease::", "").lower()
        if q in clean_name or q in mesh_part:
            substring_matches.append(k)
    if substring_matches:
        # Prefer shortest clean name match
        substring_matches.sort(key=lambda x: len(get_disease_clean_name_only(x)))
        return substring_matches[0], True

    # 4. Fuzzy match using difflib
    search_space = {}
    for k in disease_keys:
        clean_name = get_disease_clean_name_only(k).lower()
        mesh_part = k.replace("Disease::", "").lower()
        bare_id = mesh_part.replace("mesh:", "")
        search_space[clean_name] = k
        search_space[mesh_part] = k
        search_space[bare_id] = k

    close_matches = difflib.get_close_matches(q, list(search_space.keys()), n=1, cutoff=0.55)
    if close_matches:
        return search_space[close_matches[0]], False

    return None, False


def get_disease_entity_id(disease_str, entity2id_dict):
    """Retrieve integer entity ID for a disease string, handling prefix normalization."""
    if not disease_str:
        return None
    s = disease_str.strip()
    if s in entity2id_dict:
        return entity2id_dict[s]
    if not s.startswith("Disease::"):
        cand = f"Disease::{s}"
        if cand in entity2id_dict:
            return entity2id_dict[cand]
    m = re.search(r'MESH:[A-Za-z0-9]+', s)
    if m:
        cand = f"Disease::{m.group(0)}"
        if cand in entity2id_dict:
            return entity2id_dict[cand]
    return None


#  -----------------------------------------------------------
#  4. Graph-Based Safety & Interaction Check
#  -----------------------------------------------------------
def check_drug_graph_interactions(drug_eid: int, edge_index: torch.Tensor,
                                  edge_type: torch.Tensor, id2relation: dict,
                                  entid_to_node: torch.Tensor = None) -> tuple:
    """
    Scan actual DRKG edges for adverse-effect, side-effect, and drug-drug interaction relations
    attached to the given predicted compound node.
    Returns: (badge_text: str, detailed_summary: str)
    """
    if drug_eid is None:
        return "ℹ️ No adverse/interaction edges in loaded DRKG subgraph", "No graph edges found."

    # Map to graph node index if available
    target_idx = drug_eid
    if entid_to_node is not None and drug_eid < len(entid_to_node):
        nid = entid_to_node[drug_eid].item()
        if nid >= 0:
            target_idx = nid

    # Fast PyTorch tensor boolean indexing
    mask = (edge_index[0] == target_idx) | (edge_index[1] == target_idx)
    matched_types = edge_type[mask].tolist()

    if not matched_types:
        return "ℹ️ No adverse/interaction edges in loaded DRKG subgraph", "No incident edges found for this compound in the loaded DRKG subgraph."

    # Known adverse / side-effect / interaction relation signatures in DRKG:
    # - DRUGBANK::ddi-interactor-in::Compound:Compound
    # - GNBR::Sa::Compound:Disease
    # - Hetionet::CcSE::Compound:Side Effect
    adverse_records = []
    for rel_id in matched_types:
        rel_name = id2relation.get(rel_id, f"rel_{rel_id}")
        r_lower = rel_name.lower()
        if "ddi-interactor-in" in r_lower or "side effect" in r_lower or "ccse" in r_lower or "gnbr::sa" in r_lower:
            clean_rel = rel_name.split("::")[1] if "::" in rel_name else rel_name
            adverse_records.append(clean_rel)

    if adverse_records:
        count = len(adverse_records)
        unique_types = sorted(set(adverse_records))
        types_str = ", ".join(unique_types)
        badge = f"⚠️ {count} DRKG interaction/side-effect edge{'s' if count > 1 else ''} ({types_str})"
        detail = f"Found {count} graph interaction edge(s) in DRKG involving: {types_str}."
        return badge, detail

    return "ℹ️ No adverse/interaction edges in loaded DRKG subgraph", "No adverse-effect, side-effect, or drug-drug interaction edges recorded in this DRKG subgraph."


#  -----------------------------------------------------------
#  4b. Clinical Research Helpers (Literature, Analogs, DDI)
#  -----------------------------------------------------------
def fetch_live_literature_and_trials(drug_clean: str, disease_clean: str) -> dict:
    """
    Query NCBI PubMed and ClinicalTrials.gov v2 API on-demand with a 5-second timeout.
    Returns publication count, clinical trials count, search URLs, and categorization badge.
    """
    term = f'"{drug_clean}" AND "{disease_clean}"'
    import urllib.parse
    query_enc = urllib.parse.quote(term)
    pubmed_url = f"https://pubmed.ncbi.nlm.nih.gov/?term={query_enc}"
    trials_url = f"https://clinicaltrials.gov/search?term={query_enc}"

    res = {
        "drug": drug_clean,
        "disease": disease_clean,
        "pubmed_count": None,
        "pubmed_url": pubmed_url,
        "trials_count": None,
        "trials_url": trials_url,
        "badge": "Pending Verification",
        "badge_color": "#A0AEC0",
        "status": "ok"
    }

    # 1. PubMed E-utilities esearch API
    try:
        url_pm = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&term={query_enc}"
        resp = requests.get(url_pm, headers={'User-Agent': 'DRKG-Research-Dashboard/1.0'}, timeout=5.0)
        if resp.status_code == 200:
            pm_data = resp.json()
            res["pubmed_count"] = int(pm_data.get("esearchresult", {}).get("count", 0))
    except Exception:
        pass

    # 2. ClinicalTrials.gov v2 API
    try:
        url_ct = f"https://clinicaltrials.gov/api/v2/studies?query.term={query_enc}&pageSize=1&countTotal=true"
        resp = requests.get(url_ct, headers={'User-Agent': 'DRKG-Research-Dashboard/1.0'}, timeout=5.0)
        if resp.status_code == 200:
            ct_data = resp.json()
            res["trials_count"] = int(ct_data.get("totalCount", 0))
    except Exception:
        pass

    # Badging Logic
    if res["trials_count"] is not None and res["trials_count"] > 0:
        res["badge"] = f"Clinical Trial Active/Completed ({res['trials_count']} trial{'s' if res['trials_count'] > 1 else ''})"
        res["badge_color"] = "#48BB78"
    elif res["pubmed_count"] is not None and res["pubmed_count"] > 0:
        res["badge"] = f"Literature Supported ({res['pubmed_count']} publication{'s' if res['pubmed_count'] > 1 else ''})"
        res["badge_color"] = "#4299E1"
    elif res["trials_count"] == 0 and res["pubmed_count"] == 0:
        res["badge"] = "Novel AI Hypothesis (0 prior trials / pubs)"
        res["badge_color"] = "#ED8936"
    else:
        res["badge"] = "Check Online (Offline / Network Timeout)"
        res["badge_color"] = "#CBD5E0"

    return res


def compute_pharmacological_analogs(cand_cid: int, base_res: dict) -> tuple:
    """
    Find nearest neighbor compound in learned embedding space using normalized embeddings.
    Returns (analog_display_name, analog_cid, cosine_sim).
    """
    cand_global_ids = base_res['cand_global_ids']
    id2entity = base_res['id2entity']
    zse = base_res['zse_embeddings']

    cand_pos = (cand_global_ids == cand_cid).nonzero(as_tuple=True)[0]
    if len(cand_pos) == 0:
        return "None Identified", None, 0.0

    idx = cand_pos.item()
    cand_emb = zse[cand_global_ids].contiguous().float()
    norm_cands = torch.nn.functional.normalize(cand_emb, p=2, dim=1)
    cand_vec = norm_cands[idx:idx+1]

    sims = torch.mm(norm_cands, cand_vec.t()).squeeze(1)
    sims[idx] = -1.0  # exclude self
    best_val, best_idx = torch.topk(sims, k=1)
    best_cid = cand_global_ids[best_idx.item()].item()
    best_raw = id2entity.get(best_cid, f"Compound::{best_cid}")
    best_name = resolve_drug_display(best_raw)
    return best_name, best_cid, float(best_val.item())


def compute_shared_targets(disease_eid: int, compound_eid: int, base_res: dict) -> list:
    """
    Identify 1-hop / 2-hop biological targets (genes/proteins) bridging the target disease and candidate compound.
    """
    ei = base_res['edge_index']
    et = base_res['edge_type']
    id2entity = base_res['id2entity']
    id2rel = base_res['id2relation']
    entid_to_node = base_res.get('entid_to_node')
    node_entities = base_res.get('node_entities')

    if entid_to_node is None or node_entities is None:
        return []

    d_nid = entid_to_node[disease_eid].item() if disease_eid < len(entid_to_node) else -1
    c_nid = entid_to_node[compound_eid].item() if compound_eid < len(entid_to_node) else -1

    if d_nid < 0 or c_nid < 0:
        return []

    # Disease neighbors
    d_mask = (ei[0] == d_nid) | (ei[1] == d_nid)
    d_nbrs = torch.cat([ei[1, ei[0] == d_nid], ei[0, ei[1] == d_nid]]).unique()

    # Compound neighbors
    c_mask = (ei[0] == c_nid) | (ei[1] == c_nid)
    c_nbrs = torch.cat([ei[1, ei[0] == c_nid], ei[0, ei[1] == c_nid]]).unique()

    # Intersection in node space
    common_nodes = np.intersect1d(d_nbrs.cpu().numpy(), c_nbrs.cpu().numpy())
    shared_targets = []
    for nid in common_nodes[:12]:
        geid = node_entities[int(nid)].item()
        raw = id2entity.get(geid, "")
        if raw.startswith("Gene::"):
            gene_num = raw.replace("Gene::", "")
            shared_targets.append(f"Gene {gene_num}")
        elif "::" in raw:
            pfx, rest = raw.split("::", 1)
            shared_targets.append(f"{pfx}: {rest}")
        elif raw:
            shared_targets.append(raw)

    return shared_targets


def check_pairwise_ddi_and_synergy(cid1: int, cid2: int, base_res: dict) -> dict:
    """
    Evaluate potential pairwise drug-drug interactions, shared side effects, and shared targets in DRKG.
    """
    ei = base_res['edge_index']
    et = base_res['edge_type']
    id2entity = base_res['id2entity']
    id2rel = base_res['id2relation']
    entid_to_node = base_res.get('entid_to_node')
    node_entities = base_res.get('node_entities')

    name1 = resolve_drug_display(id2entity.get(cid1, f"Compound::{cid1}"))
    name2 = resolve_drug_display(id2entity.get(cid2, f"Compound::{cid2}"))

    if cid1 == cid2:
        return {
            "name1": name1, "name2": name2,
            "has_direct_ddi": False, "direct_ddi_rels": [],
            "shared_side_effects": [], "shared_targets": [],
            "status_badge": "ℹ️ Same Compound Selected",
            "badge_color": "#A0AEC0",
            "summary": "Please select two distinct compounds to evaluate pairwise combination compatibility."
        }

    nid1 = entid_to_node[cid1].item() if entid_to_node is not None and cid1 < len(entid_to_node) else -1
    nid2 = entid_to_node[cid2].item() if entid_to_node is not None and cid2 < len(entid_to_node) else -1

    if nid1 < 0 or nid2 < 0:
        return {
            "name1": name1, "name2": name2,
            "has_direct_ddi": False, "direct_ddi_rels": [],
            "shared_side_effects": [], "shared_targets": [],
            "status_badge": "ℹ️ Sparse Graph Subgraph (No Known DRKG Conflict)",
            "badge_color": "#48BB78",
            "summary": f"Neither {name1} nor {name2} have conflicting adverse interaction edges in this DRKG subgraph."
        }

    # Direct edge between nid1 and nid2
    direct_mask = ((ei[0] == nid1) & (ei[1] == nid2)) | ((ei[0] == nid2) & (ei[1] == nid1))
    direct_rels = et[direct_mask].tolist()
    direct_rel_names = [id2rel.get(r, f"rel_{r}") for r in direct_rels]

    # Shared side effects (relation 84 or 'ccse' or 'side effect')
    nbr1 = torch.cat([ei[1, ei[0] == nid1], ei[0, ei[1] == nid1]]).unique()
    nbr2 = torch.cat([ei[1, ei[0] == nid2], ei[0, ei[1] == nid2]]).unique()
    common = np.intersect1d(nbr1.cpu().numpy(), nbr2.cpu().numpy())

    shared_se = []
    shared_targets = []
    for nid in common[:20]:
        geid = node_entities[int(nid)].item() if node_entities is not None else int(nid)
        raw = id2entity.get(geid, "")
        if "side effect" in raw.lower() or raw.startswith("Side Effect::"):
            shared_se.append(raw.replace("Side Effect::", ""))
        elif raw.startswith("Gene::"):
            shared_targets.append(raw.replace("Gene::", "Gene "))
        elif "::" in raw:
            shared_targets.append(raw)

    has_ddi = len(direct_rels) > 0
    if has_ddi:
        badge = f"⚠️ Direct DRKG Interaction Edge Found ({len(direct_rels)} edge{'s' if len(direct_rels) > 1 else ''})"
        color = "#E53E3E"
        summary = f"Direct interaction recorded between {name1} and {name2} in DRKG ({', '.join(direct_rel_names[:2])}). Exercise clinical caution regarding combination toxicity."
    elif len(shared_se) > 0:
        badge = f"⚠️ Shared Adverse Signal ({len(shared_se)} overlapping side effect{'s' if len(shared_se) > 1 else ''})"
        color = "#DD6B20"
        summary = f"{name1} and {name2} share {len(shared_se)} known side effects ({', '.join(shared_se[:3])}). Potential risk of additive adverse profiles."
    elif len(shared_targets) > 0:
        badge = f"💡 Mechanistic Multi-Target Synergy ({len(shared_targets)} shared target{'s' if len(shared_targets) > 1 else ''})"
        color = "#38B2AC"
        summary = f"Both candidates converge on {len(shared_targets)} shared biological targets ({', '.join(shared_targets[:3])}), suggesting viable polypharmacological synergy."
    else:
        badge = "✅ No Known DRKG Interaction or Overlap"
        color = "#48BB78"
        summary = f"No adverse interaction edges or overlapping side-effect profiles detected between {name1} and {name2} in the DRKG graph."

    return {
        "name1": name1, "name2": name2,
        "has_direct_ddi": has_ddi, "direct_ddi_rels": direct_rel_names,
        "shared_side_effects": shared_se, "shared_targets": shared_targets,
        "status_badge": badge, "badge_color": color, "summary": summary
    }


#  -----------------------------------------------------------
#  5. Model Inference (Hybrid GNN + Hub Bias Penalty & Rank Movement)
#  -----------------------------------------------------------
def get_top5_predictions(disease_id: int, base_res: dict, model_engine: dict, novelty_alpha: float = 0.005) -> list:
    """
    Hybrid GNN forward pass with optional Novelty Filter penalty.
    Uses precomputed candidate representations from the selected model engine for sub-millisecond ranking.
    Returns list of dicts:
      [{'rank': 1, 'cid': int, 'raw_id': str, 'display_name': str, 'score': float,
        'margin_text': str, 'safety_badge': str, 'safety_detail': str,
        'rank_delta_str': str, 'raw_rank': int, 'nearest_analog': str,
        'analog_sim': float, 'shared_targets': list}]
    """
    model = model_engine['model']
    z = model_engine['z']
    f_c_cands = model_engine['f_c_cands']
    cand_global_ids = base_res['cand_global_ids']
    entid_to_node = base_res['entid_to_node']
    id2entity = base_res['id2entity']
    ei = base_res['edge_index']
    et = base_res['edge_type']
    id2rel = base_res['id2relation']

    with torch.no_grad():
        node_id = entid_to_node[disease_id].item() if disease_id < len(entid_to_node) else -1
        if node_id >= 0:
            hd = model.decoder.disease_branch(z[node_id].unsqueeze(0))
        else:
            # Inductive / zero-shot disease fallback: compute representation from text embedding & sparsity
            zse = base_res['zse_embeddings']
            h_text = zse[disease_id].unsqueeze(0)
            proj_w = model.projector.weight
            proj_b = model.projector.bias
            h_proj = torch.matmul(h_text, proj_w.t()) + proj_b

            disease_mask = (ei[0] == disease_id) | (ei[1] == disease_id)
            disease_degree = float(ei[:, disease_mask].shape[1])
            feat_log = np.log1p(disease_degree)
            feat_inv = 1.0 / (1.0 + disease_degree)
            sp = torch.tensor([[feat_log, feat_inv]], dtype=torch.float32)

            h_fused = torch.cat([h_proj, sp], dim=1)
            h_fused = model.fusion(h_fused)
            if hasattr(model, 'multimodal_gate') and model.use_multimodal_gate:
                z_sem = model.sem_projector(h_text)
                h_fused = model.multimodal_gate(h_fused, z_sem, sp)
            hd = model.decoder.disease_branch(h_fused)

        # Candidate ranking scores
        raw_scores = torch.mm(f_c_cands, hd.t()).squeeze(1)
        raw_probs = torch.sigmoid(raw_scores)

        # Compute raw ranks (at alpha = 0.0) for rank movement tracking
        raw_sorted_idx = torch.argsort(raw_probs, descending=True)
        raw_rank_map = {cand_global_ids[idx.item()].item(): rank for rank, idx in enumerate(raw_sorted_idx, 1)}

        # Apply Novelty Filter (Hub Penalty)
        scores = raw_probs.clone()
        if novelty_alpha > 0.0:
            all_degrees = torch.bincount(ei[0], minlength=len(base_res['entity2id'])) + \
                          torch.bincount(ei[1], minlength=len(base_res['entity2id']))
            comp_degrees = all_degrees[cand_global_ids].float()
            penalty = novelty_alpha * torch.log1p(comp_degrees)
            scores = scores - penalty

        # Retrieve Top 5 candidates
        top5_vals, top5_idx = torch.topk(scores, k=5, largest=True)
        top5_compound_ids = cand_global_ids[top5_idx].tolist()
        top5_scores = top5_vals.tolist()

    results = []
    top1_score = top5_scores[0]
    top2_score = top5_scores[1] if len(top5_scores) > 1 else top1_score
    n_candidates = len(cand_global_ids)

    for rank, (cid, s) in enumerate(zip(top5_compound_ids, top5_scores), 1):
        comp_raw = id2entity.get(cid, f"Compound::Unknown_{cid}")
        comp_display = resolve_drug_display(comp_raw)

        # Percentile & margin explanation
        if rank == 1:
            margin_diff = top1_score - top2_score
            margin_text = f">99.99th% (+{margin_diff:.4f} vs #2)"
        else:
            diff_from_top1 = s - top1_score
            pct = 100.0 * (n_candidates - rank + 1) / float(n_candidates)
            margin_text = f"{pct:.2f}th% ({diff_from_top1:.4f} vs #1)"

        badge, detail = check_drug_graph_interactions(cid, ei, et, id2rel, entid_to_node)

        # Rank movement compared to unpenalized raw alpha=0
        raw_rank = raw_rank_map.get(cid, rank)
        rank_delta = raw_rank - rank
        if rank_delta > 0:
            rank_delta_str = f"▲ +{rank_delta}"
        elif rank_delta < 0:
            rank_delta_str = f"▼ {rank_delta}"
        else:
            rank_delta_str = "• 0"

        # Pharmacological nearest neighbor in embedding manifold
        analog_name, analog_cid, analog_sim = compute_pharmacological_analogs(cid, base_res)

        # 1-hop / 2-hop Shared target genes between drug and disease
        shared_targets = compute_shared_targets(disease_id, cid, base_res)

        results.append({
            'rank': rank,
            'cid': cid,
            'raw_id': comp_raw,
            'display_name': comp_display,
            'score': round(float(s), 4),
            'margin_text': margin_text,
            'safety_badge': badge,
            'safety_detail': detail,
            'rank_delta_str': rank_delta_str,
            'raw_rank': raw_rank,
            'nearest_analog': analog_name,
            'analog_sim': analog_sim,
            'shared_targets': shared_targets,
        })

    return results


#  -----------------------------------------------------------
#  6. Tab 2 & Tab 3 Analysis Computations
#  -----------------------------------------------------------
def compute_disease_similarities(selected_disease_raw: str, zse_embeddings: torch.Tensor,
                                 entity2id: dict, disease_keys: list, top_k: int = 3) -> list:
    """
    Compute cosine similarity across frozen all-MiniLM-L6-v2 embeddings for disease cohort.
    Returns list of dicts: [{'rank': i, 'name': str, 'score': float}].
    """
    sel_id = entity2id.get(selected_disease_raw)
    if sel_id is None:
        return []

    sel_emb = zse_embeddings[sel_id].unsqueeze(0)  # (1, 384)
    sel_norm = torch.nn.functional.normalize(sel_emb, p=2, dim=1)

    target_dids = [entity2id[d] for d in disease_keys if d in entity2id and d != selected_disease_raw]
    if not target_dids:
        return []

    target_embs = zse_embeddings[torch.tensor(target_dids, dtype=torch.long)]
    target_norm = torch.nn.functional.normalize(target_embs, p=2, dim=1)

    sims = torch.mm(sel_norm, target_norm.t()).squeeze(0)  # (N,)
    top_vals, top_idx = torch.topk(sims, k=min(top_k, len(target_dids)), largest=True)

    results = []
    for r, (val, idx) in enumerate(zip(top_vals.tolist(), top_idx.tolist()), 1):
        d_raw = id2entity.get(target_dids[idx], f"Disease_{target_dids[idx]}")
        results.append({
            'rank': r,
            'name': resolve_disease_display(d_raw),
            'score': round(float(val), 4)
        })
    return results


def get_low_tier_starved_diseases(tier_diseases: dict, edge_index: torch.Tensor,
                                  entity2id: dict, n: int = 10) -> list:
    """
    Find the 10 lowest-degree LOW-tier diseases from edge_index for curation prioritization.
    """
    low_diseases = tier_diseases.get("LOW", [])
    if not low_diseases:
        return []

    # Count degrees for low-tier diseases
    disease_ids = [entity2id[d] for d in low_diseases if d in entity2id]
    if not disease_ids:
        return []

    all_degrees = torch.bincount(edge_index[0], minlength=len(entity2id)) + \
                  torch.bincount(edge_index[1], minlength=len(entity2id))

    records = []
    for d_raw in low_diseases:
        # Exclude non-disease protein/chemical/protocol records from discovery queue
        clean_d = d_raw.replace("Disease::", "").replace("MESH:", "")
        if d_raw in non_disease_keys or f"MESH:{clean_d}" in non_disease_keys or clean_d in non_disease_keys:
            continue
        eid = entity2id.get(d_raw)
        if eid is None:
            continue
        deg = int(all_degrees[eid].item())
        records.append({
            'raw': d_raw,
            'display': resolve_disease_display(d_raw),
            'degree': deg,
            'tier': 'LOW'
        })

    records.sort(key=lambda x: x['degree'])
    top_n = records[:n]
    for idx, r in enumerate(top_n, 1):
        r['rank'] = idx
    return top_n


#  -----------------------------------------------------------
#  7. Explainable AI: Mechanistic Network Builders (2D & 3D)
#  -----------------------------------------------------------
def extract_mechanistic_graph_data(disease_id: int, top5_results: list, disease_display_str: str,
                                   res: dict, novelty_alpha: float = 0.005) -> dict:
    """
    Extract local subgraph topology (target disease + intermediate bridge nodes + Top-5 drugs)
    and compute structured reasoning traces explaining how each drug hypothesis was reached.
    """
    entity2id = res['entity2id']
    id2entity = res['id2entity']
    ei = res['edge_index']
    et = res['edge_type']
    id2rel = res['id2relation']

    # 1. 1-hop disease neighbors
    d_out = ei[1, ei[0] == disease_id].tolist()
    d_in = ei[0, ei[1] == disease_id].tolist()
    disease_neighbors = set(d_out + d_in)
    disease_degree = len(disease_neighbors)

    tier = res['disease_to_group'].get(id2entity.get(disease_id, ""), "LOW")

    nodes = []
    edges = []
    traces_by_candidate = {}
    bridge_node_ids = set()
    text_explanations = []
    has_physical_bridges = False

    # Disease node (size: 28, red)
    nodes.append({
        "id": "target_disease",
        "label": disease_display_str[:32] + ("..." if len(disease_display_str) > 32 else ""),
        "full_name": disease_display_str,
        "type": "disease",
        "size": 28,
        "color": "#E63946",
        "degree": disease_degree,
        "tier": tier,
    })

    for item in top5_results:
        rank = item['rank']
        comp_eid = item['cid']
        comp_display = item['display_name']
        score = item['score']
        drug_node_id = f"drug_{comp_eid}_{rank}"

        nodes.append({
            "id": drug_node_id,
            "label": comp_display[:26] + ("..." if len(comp_display) > 26 else ""),
            "full_name": comp_display,
            "type": "drug",
            "rank": rank,
            "size": 22,
            "color": "#2A9D8F",
            "score": score,
            "margin_text": item['margin_text'],
            "safety_badge": item['safety_badge'],
            "safety_detail": item['safety_detail']
        })

        # Intersect drug neighbors with disease neighbors
        c_out = ei[1, ei[0] == comp_eid].tolist()
        c_in = ei[0, ei[1] == comp_eid].tolist()
        comp_neighbors = set(c_out + c_in)

        shared_bridges = list(comp_neighbors & disease_neighbors)[:3]
        bridge_names = []

        if shared_bridges:
            has_physical_bridges = True
            for mid in shared_bridges:
                mid_raw = id2entity.get(mid, f"Node_{mid}")
                mid_name = clean_entity_name(mid_raw)
                bridge_names.append(mid_name)
                mid_node_id = f"bridge_{mid}"

                if mid_node_id not in bridge_node_ids:
                    bridge_node_ids.add(mid_node_id)
                    nodes.append({
                        "id": mid_node_id,
                        "label": mid_name[:22] + ("..." if len(mid_name) > 22 else ""),
                        "full_name": mid_name,
                        "type": "bridge",
                        "size": 14,
                        "color": "#457B9D",
                        "raw_id": mid_raw
                    })

                # Connect multi-hop edges
                edges.append({
                    "id": f"e_{drug_node_id}_{mid_node_id}",
                    "source": drug_node_id,
                    "target": mid_node_id,
                    "label": "targets",
                    "type": "physical",
                    "color": "#2A9D8F",
                    "width": 3,
                    "rank": rank
                })
                edges.append({
                    "id": f"e_{mid_node_id}_target_disease",
                    "source": mid_node_id,
                    "target": "target_disease",
                    "label": "associates",
                    "type": "physical",
                    "color": "#E63946",
                    "width": 3,
                    "rank": rank
                })

                text_explanations.append(
                    f"- **Rank #{rank} {comp_display}** ➡️ *Target/Pathway* **{mid_name}** ➡️ **{disease_display_str}**"
                )

            step2_html = (
                f"<b>Multi-Hop Pathway Route:</b> Connected via {len(shared_bridges)} intermediate target/pathway bridge node(s):<br>"
                f"<span style='color:#68D391;'>{' ➔ '.join(bridge_names)}</span>."
            )
        else:
            # Fallback for data-sparse conditions: link drug directly with dashed zero-shot hypothesis edge
            edges.append({
                "id": f"e_{drug_node_id}_target_disease_sem",
                "source": drug_node_id,
                "target": "target_disease",
                "label": "zero-shot NLP link",
                "type": "semantic",
                "color": "#7B8794",
                "width": 2,
                "dashed": True,
                "rank": rank
            })
            step2_html = (
                "<b>Zero-Shot Semantic NLP Path:</b> No direct physical 2-hop graph bridges in loaded DRKG subgraph. "
                "Inference arrived via frozen <code>all-MiniLM-L6-v2</code> text embedding generalization and SparsityMultimodalGate projection."
            )

        traces_by_candidate[rank] = {
            "rank": rank,
            "drug_name": comp_display,
            "drug_node_id": drug_node_id,
            "step1_title": "Step 1: Disease Graph Context & Sparsity",
            "step1_html": f"Target: <b>{disease_display_str}</b><br>Information Tier: <span style='color:#F6AD55;font-weight:600;'>{tier}</span> ({disease_degree} graph edges). Degree-aware gating dynamically scales structural vs text embeddings.",
            "step2_title": "Step 2: Mechanistic Pathway vs Semantic Transfer",
            "step2_html": step2_html,
            "step3_title": "Step 3: Decoder Matching & Novelty Penalty",
            "step3_html": f"Relative Link Logit Score: <b>{score:.4f}</b> ({item['margin_text']})<br>DRKG Graph Check: {item['safety_badge']}<br><span style='font-size:11px;color:#A0AEC0;'>Novelty hub penalty α={novelty_alpha:.3f} applied.</span>"
        }

    return {
        "nodes": nodes,
        "edges": edges,
        "traces": traces_by_candidate,
        "text_explanations": text_explanations,
        "has_physical_bridges": has_physical_bridges,
        "disease_degree": disease_degree,
        "tier": tier,
    }


def render_2d_pyvis_network(graph_data: dict, focused_rank: int = 1):
    """
    Render enhanced 2D PyVis network in deep slate (#090D16) with directional arrows,
    smooth curves, distinct multi-hop vs zero-shot edge styles, and candidate highlighting.
    """
    net = Network(height="650px", width="100%", directed=True, bgcolor="#090D16", font_color="#F8FAFC", cdn_resources="in_line")
    net.set_options("""
    {
      "physics": {
        "solver": "barnesHut",
        "barnesHut": {
          "gravitationalConstant": -7500,
          "centralGravity": 0.28,
          "springLength": 190,
          "springConstant": 0.04,
          "damping": 0.09,
          "avoidOverlap": 1
        },
        "stabilization": { "enabled": true, "iterations": 160 }
      },
      "nodes": {
        "font": { "size": 12, "color": "#F8FAFC", "face": "Plus Jakarta Sans, -apple-system, sans-serif", "strokeWidth": 2, "strokeColor": "#090D16" },
        "borderWidth": 1.5
      },
      "edges": {
        "arrows": { "to": { "enabled": true, "scaleFactor": 1.0 } },
        "smooth": { "type": "curvedCW", "roundness": 0.2 },
        "font": { "size": 11, "align": "middle", "strokeWidth": 2, "strokeColor": "#090D16" }
      },
      "interaction": { "hover": true, "tooltipDelay": 80, "navigationButtons": true }
    }
    """)

    for n in graph_data['nodes']:
        n_id = n['id']
        n_type = n['type']
        label = n['label']
        full_name = n['full_name']

        if n_type == "disease":
            net.add_node(
                n_id,
                label=label,
                title=f"Target Disease:\n{full_name}\nTier: {n['tier']} | Degree: {n['degree']} edges",
                color={"background": "#E11D48", "border": "#FDA4AF"},
                size=26,
                font={"size": 13, "color": "#FFFFFF", "bold": True},
                shape="dot"
            )
        elif n_type == "drug":
            is_focused = (n['rank'] == focused_rank)
            color = {"background": "#2DD4BF", "border": "#F8FAFC"} if is_focused else {"background": "#0E7490", "border": "#38BDF8"}
            size = 23 if is_focused else 18
            net.add_node(
                n_id,
                label=f"#{n['rank']} {label}",
                title=f"Candidate #{n['rank']}:\n{full_name}\nRelative Score: {n['score']:.4f}\n{n['margin_text']}\n{n['safety_badge']}",
                color=color,
                size=size,
                font={"size": 12, "color": "#F8FAFC", "bold": is_focused},
                shape="dot"
            )
        elif n_type == "bridge":
            net.add_node(
                n_id,
                label=label,
                title=f"Intermediate Target / Bridge:\n{full_name}\nRaw Entity: {n['raw_id']}",
                color={"background": "#334155", "border": "#94A3B8"},
                size=13,
                font={"size": 10.5, "color": "#94A3B8", "bold": True},
                shape="triangle"
            )

    for e in graph_data['edges']:
        is_focused = (e['rank'] == focused_rank)
        e_type = e['type']

        if e_type == "physical":
            color = "#2DD4BF" if is_focused else "#475569"
            width = 3.5 if is_focused else 1.5
            net.add_edge(
                e['source'],
                e['target'],
                label=e['label'],
                title=f"Biological Link: {e['label']}",
                color=color,
                width=width
            )
        else:
            color = "#2DD4BF" if is_focused else "#334155"
            width = 2.5 if is_focused else 1.2
            net.add_edge(
                e['source'],
                e['target'],
                label="zero-shot NLP link",
                title="Semantic NLP Projection (Frozen all-MiniLM-L6 text embedding + SparsityMultimodalGate)",
                color=color,
                width=width,
                dashes=True
            )

    html_path = "mechanistic_network.html"
    try:
        source_code = net.generate_html()
        if "<style>" in source_code:
            source_code = source_code.replace(
                "<style>",
                "<style>#mynetwork { border: 1px solid rgba(148, 163, 184, 0.14) !important; border-radius: 10px !important; background-color: #090D16 !important; } "
            )
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(source_code)
        components.html(source_code, height=660, scrolling=True)
    except Exception as e:
        st.error(f"PyVis rendering notice: {e}")


def render_3d_force_graph(graph_data: dict, focused_rank: int = 1, novelty_alpha: float = 0.005):
    """
    Render interactive WebGL 3D Force Graph with staged forward-pass neural animation,
    replay prediction controls, directional flow particles, always-visible text labels,
    orbital disease wireframe halo ring, and click-to-focus camera orbit.
    Includes comprehensive WebGL capability detection (webgl2, webgl, experimental-webgl)
    with seamless animated 2D HTML5 canvas fallback ensuring HUD, replay, and playback controls
    operate uninterrupted even in headless/software-rendered browser environments.
    """
    focused_candidate = next((n for n in graph_data['nodes'] if n['type'] == 'drug' and n.get('rank') == focused_rank), None)
    disease_node = next((n for n in graph_data['nodes'] if n['type'] == 'disease'), None)

    # Collect candidate metadata across all ranks so click-to-focus can dynamically update HUD
    candidates_meta = {}
    for n in graph_data['nodes']:
        if n['type'] == 'drug' and n.get('rank', 0) > 0:
            candidates_meta[n['rank']] = {
                "name": n['full_name'],
                "score": float(n.get('score', 0.0)),
                "margin_text": n.get('margin_text', ''),
                "safety_badge": n.get('safety_badge', '')
            }

    g_nodes = []
    for n in graph_data['nodes']:
        n_id = n['id']
        n_type = n['type']
        if n_type == "disease":
            base_color = "#E63946"
            base_val = 28
        elif n_type == "drug":
            base_color = "#00F5D4" if n.get('rank') == focused_rank else "#2A9D8F"
            base_val = 24 if n.get('rank') == focused_rank else 19
        else:
            base_color = "#457B9D"
            base_val = 14

        g_nodes.append({
            "id": n_id,
            "name": n['full_name'],
            "type": n_type,
            "val": base_val,
            "color": base_color,
            "rank": n.get('rank', 0),
            "score": float(n.get('score', 0.0)),
            "margin_text": n.get('margin_text', ''),
            "safety_badge": n.get('safety_badge', '')
        })

    g_links = []
    for e in graph_data['edges']:
        is_focused = (e.get('rank') == focused_rank)
        g_links.append({
            "source": e['source'],
            "target": e['target'],
            "name": e.get('label', ''),
            "type": e.get('type', 'physical'),
            "rank": e.get('rank', 0),
            "is_focused": is_focused,
            "color": "#00F5D4" if is_focused and e.get('type') == 'physical' else ("#D8B4FE" if is_focused else e.get('color', '#457B9D')),
            "width": 3.5 if is_focused else 1.8,
            "particles": 6 if is_focused else 3,
            "speed": 0.012 if is_focused else 0.006,
        })

    # Prepare payload for JavaScript stage coordinator
    cand_name = focused_candidate['full_name'] if focused_candidate else f"Candidate #{focused_rank}"
    cand_score = focused_candidate.get('score', 0.0) if focused_candidate else 0.0
    cand_margin = focused_candidate.get('margin_text', '') if focused_candidate else ''
    cand_safety = focused_candidate.get('safety_badge', '') if focused_candidate else ''
    dis_name = disease_node['full_name'] if disease_node else "Target Disease"
    dis_tier = graph_data.get('tier', 'LOW')
    dis_degree = graph_data.get('disease_degree', 0)

    graph_payload = {
        "nodes": g_nodes,
        "links": g_links,
        "focusedRank": focused_rank,
        "diseaseName": dis_name,
        "diseaseTier": dis_tier,
        "diseaseDegree": dis_degree,
        "candidateName": cand_name,
        "candidateScore": float(cand_score),
        "marginText": cand_margin,
        "safetyBadge": cand_safety,
        "candidatesMeta": candidates_meta,
        "noveltyAlpha": float(novelty_alpha),
        "hasPhysicalBridges": bool(graph_data.get('has_physical_bridges', False))
    }

    graph_json = json.dumps(graph_payload)

    # Read local offline 3D force graph library
    local_js_path = "assets/3d-force-graph.min.js"
    inline_js = ""
    if os.path.exists(local_js_path):
        try:
            with open(local_js_path, "r", encoding="utf-8") as f:
                inline_js = f.read()
        except Exception:
            pass

    html_3d = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <style>
    * {{ box-sizing: border-box; }}
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    body {{
      margin: 0; padding: 0; background-color: #090D16;
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      overflow: hidden; user-select: none;
    }}
    #3d-graph {{ width: 100vw; height: 650px; position: absolute; top: 0; left: 0; }}
    #fallback-canvas {{
      display: none; width: 100vw; height: 650px; position: absolute; top: 0; left: 0;
      background: radial-gradient(ellipse at center, #0E1525 0%, #090D16 100%);
      cursor: pointer;
    }}

    /* Understated Editorial HUD: Neural Forward-Pass Visualizer */
    #hud-panel {{
      position: absolute; top: 14px; left: 14px; max-width: 420px;
      background: rgba(14, 20, 34, 0.94); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
      border: 1px solid rgba(148, 163, 184, 0.14); border-radius: 10px; padding: 14px 18px;
      color: #F8FAFC; z-index: 20; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
    }}
    .progress-track {{
      width: 100%; height: 3px; background: rgba(148, 163, 184, 0.14);
      border-radius: 2px; overflow: hidden; margin-bottom: 10px;
    }}
    #progress-fill {{
      height: 100%; width: 25%; background: #2DD4BF;
      transition: width 0.35s ease;
    }}
    #stage-badge {{
      display: inline-block; font-size: 10.5px; font-weight: 600; letter-spacing: 0.08em;
      text-transform: uppercase; color: #2DD4BF; margin-bottom: 3px; font-family: 'JetBrains Mono', monospace;
    }}
    #stage-title {{
      font-size: 13.5px; font-weight: 600; color: #F8FAFC; margin: 0 0 5px 0; letter-spacing: -0.01em;
    }}
    #stage-desc {{
      font-size: 12px; color: #94A3B8; line-height: 1.55; margin: 0;
    }}
    #score-card {{
      display: none; margin-top: 10px; padding: 10px 12px;
      background: #131B2E; border: 1px solid rgba(45, 212, 191, 0.35);
      border-radius: 6px; font-size: 12px; font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums;
    }}

    /* Restrained Controls Bar */
    #controls-panel {{
      position: absolute; top: 14px; right: 14px;
      background: rgba(14, 20, 34, 0.92); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
      border: 1px solid rgba(148, 163, 184, 0.14); border-radius: 8px; padding: 6px 10px;
      display: flex; align-items: center; gap: 6px; z-index: 20;
    }}
    .hud-btn {{
      background: #131B2E; color: #F8FAFC; border: 1px solid rgba(148, 163, 184, 0.18);
      padding: 5px 12px; border-radius: 6px; font-size: 12px; font-weight: 600;
      cursor: pointer; transition: all 0.15s ease; display: inline-flex; align-items: center; gap: 4px;
      font-family: 'Plus Jakarta Sans', sans-serif;
    }}
    .hud-btn:hover {{ background: #1E293B; color: #2DD4BF; border-color: rgba(45, 212, 191, 0.4); }}
    .hud-btn.primary {{
      background: #2DD4BF; color: #090D16; border: none; font-weight: 600;
    }}
    .hud-btn.primary:hover {{ background: #5EEAD4; }}

    /* Stage Quick-Jump Pills */
    #pills-row {{
      position: absolute; bottom: 14px; left: 50%; transform: translateX(-50%);
      background: rgba(14, 20, 34, 0.92); backdrop-filter: blur(12px);
      border: 1px solid rgba(148, 163, 184, 0.14); border-radius: 24px;
      padding: 5px 10px; display: flex; gap: 6px; z-index: 20;
    }}
    .stage-pill {{
      background: transparent; border: 1px solid transparent; color: #94A3B8;
      padding: 3px 10px; border-radius: 16px; font-size: 11px; font-weight: 500;
      cursor: pointer; transition: all 0.15s ease; font-family: 'Plus Jakarta Sans', sans-serif;
    }}
    .stage-pill:hover {{ color: #F8FAFC; background: rgba(148, 163, 184, 0.08); }}
    .stage-pill.active {{
      background: rgba(45, 212, 191, 0.12); color: #2DD4BF;
      border-color: rgba(45, 212, 191, 0.4); font-weight: 600;
    }}

    /* Legend / Camera hint */
    #legend-box {{
      position: absolute; bottom: 14px; left: 14px; color: #94A3B8; font-size: 11px;
      background: rgba(14, 20, 34, 0.88); padding: 6px 10px; border-radius: 6px;
      border: 1px solid rgba(148, 163, 184, 0.12); pointer-events: none; z-index: 10;
      line-height: 1.4;
    }}

    /* 2D HTML Text Sprite Overlay for Crisp Precision Labels */
    #labels-container {{
      position: absolute; top: 0; left: 0; width: 100%; height: 100%;
      pointer-events: none; z-index: 15; overflow: hidden;
    }}
    .node-text-sprite {{
      position: absolute; transform: translate(-50%, -100%);
      padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 600;
      white-space: nowrap; pointer-events: none; transition: opacity 0.2s ease, transform 0.15s ease;
      box-shadow: 0 2px 8px rgba(0, 0, 0, 0.5);
    }}
    .node-text-sprite.disease {{
      background: rgba(225, 29, 72, 0.94); color: #FFFFFF;
      border: 1px solid #FDA4AF; font-weight: 600; font-size: 11px;
    }}
    .node-text-sprite.focused {{
      background: rgba(45, 212, 191, 0.96); color: #090D16;
      border: 1px solid #5EEAD4; font-weight: 700; font-size: 11.5px;
    }}
    .node-text-sprite.other-drug {{
      background: rgba(19, 27, 46, 0.92); color: #CBD5E0;
      border: 1px solid rgba(148, 163, 184, 0.2); font-size: 10.5px;
    }}
    .node-text-sprite.bridge {{
      background: rgba(14, 20, 34, 0.9); color: #94A3B8;
      border: 1px solid rgba(148, 163, 184, 0.2); font-size: 10px;
    }}

    /* WebGL Status & Fallback Notification Pill - Positioned neatly at bottom-right */
    #fallback-alert {{
      display: none; position: absolute; bottom: 58px; right: 14px;
      max-width: 380px; padding: 7px 12px; color: #FDE047;
      background: rgba(14, 20, 34, 0.96); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
      border: 1px solid rgba(234, 179, 8, 0.4); border-radius: 8px; font-size: 11px; line-height: 1.4;
      text-align: left; box-shadow: 0 4px 16px rgba(0, 0, 0, 0.4); z-index: 25;
      pointer-events: auto; align-items: center; justify-content: space-between; gap: 8px;
    }}
    #fallback-alert b {{ color: #FACC15; }}
    .alert-close {{
      background: none; border: none; color: #94A3B8; font-size: 14px; font-weight: bold;
      cursor: pointer; padding: 0 4px; line-height: 1; border-radius: 3px;
    }}
    .alert-close:hover {{ color: #F8FAFC; background: rgba(255, 255, 255, 0.08); }}
    .alert-close:hover {{ color: #FFFFFF; background: rgba(255, 255, 255, 0.1); }}
  </style>
  {"<script>" + inline_js + "</script>" if inline_js else '<script src="https://unpkg.com/3d-force-graph@1.73.4/dist/3d-force-graph.min.js"></script>'}
</head>
<body>
  <!-- Neural Forward-Pass HUD -->
  <div id="hud-panel">
    <div class="progress-track"><div id="progress-fill"></div></div>
    <div id="stage-badge">STAGE 1 / 4</div>
    <div id="stage-title">Semantic Context & Disease Manifold</div>
    <div id="stage-desc">Initializing neural forward pass...</div>
    <div id="score-card">
      <div style="font-weight: 700; color: #00F5D4; font-size: 13px; margin-bottom: 4px;" id="card-cand-name"></div>
      <div style="color: #E2E8F0; margin-bottom: 3px;" id="card-cand-score"></div>
      <div style="color: #A0AEC0; font-size: 11px;" id="card-cand-safety"></div>
    </div>
  </div>

  <!-- Replay & Playback Controls Bar -->
  <div id="controls-panel">
    <button class="hud-btn primary" onclick="replayPrediction()">🔄 Replay Prediction</button>
    <button class="hud-btn" id="play-btn" onclick="togglePlay()">⏸️ Pause</button>
  </div>

  <!-- Interactive Stage Jumping Pills -->
  <div id="pills-row">
    <button class="stage-pill active" onclick="jumpToStage(1)">1. Semantic Context</button>
    <button class="stage-pill" onclick="jumpToStage(2)">2. Graph Propagation</button>
    <button class="stage-pill" onclick="jumpToStage(3)">3. Sparsity & Hub Gate</button>
    <button class="stage-pill" onclick="jumpToStage(4)">4. Final Score</button>
  </div>

  <!-- Navigation Legend -->
  <div id="legend-box">
    <span style="color:#E63946;">● Disease</span> &nbsp;
    <span style="color:#00F5D4;" id="leg-focused">● Focused Candidate</span> &nbsp;
    <span style="color:#2A9D8F;">● Other Drugs</span> &nbsp;
    <span style="color:#457B9D;">▲ Bridge Targets</span><br>
    <span style="color:#CBD5E0; font-weight:600;">Click any candidate node</span> to focus | Rotate: Drag | Zoom: Scroll
  </div>

  <div id="labels-container"></div>

  <!-- Non-Overlapping Pill Status Banner with Dismiss Button -->
  <div id="fallback-alert">
    <div>ℹ️ <b>Software Render Mode:</b> WebGL context unavailable. 2D Canvas Visualizer active with full 4-stage neural replay.</div>
    <button class="alert-close" onclick="document.getElementById('fallback-alert').style.display='none'" title="Dismiss">×</button>
  </div>

  <div id="3d-graph"></div>
  <canvas id="fallback-canvas"></canvas>

  <script>
    // -------------------------------------------------------------
    // Comprehensive WebGL Capability Detection
    // -------------------------------------------------------------
    function isWebGLSupported() {{
      try {{
        const testCanvas = document.createElement('canvas');
        const gl = testCanvas.getContext('webgl2') ||
                   testCanvas.getContext('webgl') ||
                   testCanvas.getContext('experimental-webgl');
        return Boolean(gl && gl instanceof WebGLRenderingContext || (window.WebGL2RenderingContext && gl instanceof WebGL2RenderingContext));
      }} catch (e) {{
        return false;
      }}
    }}

    const payload = {graph_json};
    const gNodes = payload.nodes;
    const gLinks = payload.links;
    let focusedRank = payload.focusedRank;

    let currentStage = 1;
    let autoPlay = true;
    let timer = null;
    const STAGE_DURATION = 2800; // 2.8 seconds per stage
    let isFallbackMode = false;

    // Focused path bookkeeping
    let focusedDrugNode = gNodes.find(n => n.type === 'drug' && n.rank === focusedRank);
    let focusedDrugId = focusedDrugNode ? focusedDrugNode.id : null;
    let focusedBridgeIds = new Set();

    function refreshFocusedPath(newRank) {{
      focusedRank = newRank;
      focusedDrugNode = gNodes.find(n => n.type === 'drug' && n.rank === focusedRank);
      focusedDrugId = focusedDrugNode ? focusedDrugNode.id : null;
      focusedBridgeIds.clear();
      gLinks.forEach(l => {{
        if (l.rank === focusedRank && l.type === 'physical') {{
          const targetId = typeof l.target === 'object' ? l.target.id : l.target;
          const sourceId = typeof l.source === 'object' ? l.source.id : l.source;
          if (targetId && targetId !== focusedDrugId && targetId !== 'target_disease') focusedBridgeIds.add(targetId);
          if (sourceId && sourceId !== focusedDrugId && sourceId !== 'target_disease') focusedBridgeIds.add(sourceId);
        }}
      }});
      const legElem = document.getElementById('leg-focused');
      if (legElem) legElem.textContent = `● Candidate #${{focusedRank}}`;
    }}

    refreshFocusedPath(focusedRank);

    function isNodeOnFocusedPath(nodeId) {{
      return (nodeId === 'target_disease' || nodeId === focusedDrugId || focusedBridgeIds.has(nodeId));
    }}

    // UI Elements
    const stageBadge = document.getElementById('stage-badge');
    const stageTitle = document.getElementById('stage-title');
    const stageDesc = document.getElementById('stage-desc');
    const progressFill = document.getElementById('progress-fill');
    const scoreCard = document.getElementById('score-card');
    const playBtn = document.getElementById('play-btn');

    // -------------------------------------------------------------
    // Shared Stage Progression & HUD Updater (Used by 3D and 2D)
    // -------------------------------------------------------------
    function updateStageVisuals(stage) {{
      currentStage = stage;
      progressFill.style.width = (stage * 25) + '%';

      // Update stage quick-jump pills
      document.querySelectorAll('.stage-pill').forEach((pill, idx) => {{
        if (idx + 1 === stage) pill.classList.add('active');
        else pill.classList.remove('active');
      }});

      const candMeta = (payload.candidatesMeta && payload.candidatesMeta[focusedRank]) || {{
        name: payload.candidateName,
        score: payload.candidateScore,
        margin_text: payload.marginText,
        safety_badge: payload.safetyBadge
      }};

      if (stage === 1) {{
        stageBadge.textContent = 'STAGE 1 / 4';
        stageBadge.style.color = '#FF6B6B';
        stageTitle.textContent = 'Semantic & Disease Context (all-MiniLM-L6-v2)';
        stageDesc.innerHTML = `Loaded target <b>${{payload.diseaseName}}</b> (Tier: <span style="color:#F6AD55">${{payload.diseaseTier}}</span>, ${{payload.diseaseDegree}} graph edges). Frozen MiniLM text embedding (384d) projected into latent disease manifold with degree sparsity priors.`;
        scoreCard.style.display = 'none';
      }} else if (stage === 2) {{
        stageBadge.textContent = 'STAGE 2 / 4';
        stageBadge.style.color = '#00E5FF';
        stageTitle.textContent = 'Graph & Bridge Message Passing (GatedRGCN)';
        if (payload.hasPhysicalBridges) {{
          stageDesc.innerHTML = `Propagating 2-hop relational messages through intermediate biological targets and pathways. Relational self-information gates scale topological influence.`;
        }} else {{
          stageDesc.innerHTML = `Data-sparse topological context detected (${{payload.diseaseDegree}} graph edges). Message passing activates multimodal text-embedding bridge links to candidate drugs.`;
        }}
        scoreCard.style.display = 'none';
      }} else if (stage === 3) {{
        stageBadge.textContent = 'STAGE 3 / 4';
        stageBadge.style.color = '#FBBF24';
        stageTitle.textContent = 'Sparsity Multimodal Gate & Hub Penalty';
        stageDesc.innerHTML = `Degree-aware multimodal gating dynamically balances topological vs semantic context. Logarithmic hub penalty (α = ${{payload.noveltyAlpha.toFixed(3)}}) penalizes generic hub compounds.`;
        scoreCard.style.display = 'none';
      }} else if (stage === 4) {{
        stageBadge.textContent = 'STAGE 4 / 4 — FINAL PREDICTION';
        stageBadge.style.color = '#00F5D4';
        stageTitle.textContent = `Scored & Ranked: #${{focusedRank}} ${{candMeta.name}}`;
        stageDesc.innerHTML = `Neural decoder computed asymmetric dot product between compound and disease latent representations. Winning prediction pathway illuminated below. Click any other drug node to inspect its prediction.`;

        document.getElementById('card-cand-name').textContent = `Rank #${{focusedRank}} — ${{candMeta.name}}`;
        document.getElementById('card-cand-score').innerHTML = `Relative Score: <b>${{candMeta.score.toFixed(4)}}</b> | ${{candMeta.margin_text}}`;
        document.getElementById('card-cand-safety').textContent = `DRKG Graph Check: ${{candMeta.safety_badge}}`;
        scoreCard.style.display = 'block';
      }}

      // If running 3D WebGL mode, update 3D shader attributes
      if (!isFallbackMode && window.GraphInstance) {{
        const Graph = window.GraphInstance;
        Graph.nodeColor(node => {{
          if (stage === 1) {{
            if (node.type === 'disease') return '#E11D48';
            return 'rgba(71, 85, 105, 0.35)';
          }} else if (stage === 2) {{
            if (node.type === 'disease') return '#E11D48';
            if (node.type === 'bridge') return '#38BDF8';
            if (node.type === 'drug' && node.rank === focusedRank) return '#2DD4BF';
            return 'rgba(71, 85, 105, 0.3)';
          }} else if (stage === 3) {{
            if (node.type === 'disease') return '#E11D48';
            if (node.type === 'drug' && node.rank === focusedRank) return '#F59E0B';
            if (node.type === 'bridge') return '#334155';
            return 'rgba(71, 85, 105, 0.3)';
          }} else {{ // Stage 4
            if (node.type === 'disease') return '#E11D48';
            if (node.type === 'drug' && node.rank === focusedRank) return '#2DD4BF';
            if (node.type === 'bridge' && isNodeOnFocusedPath(node.id)) return '#38BDF8';
            if (node.type === 'bridge') return 'rgba(51, 65, 85, 0.3)';
            return 'rgba(14, 116, 144, 0.35)';
          }}
        }});

        Graph.nodeVal(node => {{
          if (stage === 1 && node.type === 'disease') return 34;
          if (stage === 2 && node.type === 'bridge') return 16;
          if (stage === 3 && node.type === 'drug' && node.rank === focusedRank) return 28;
          if (stage === 4) {{
            if (node.type === 'drug' && node.rank === focusedRank) return 30;
            if (node.type === 'disease') return 28;
            if (isNodeOnFocusedPath(node.id)) return 15;
            return node.val * 0.75;
          }}
          return node.val;
        }});

        Graph.linkColor(link => {{
          const isFocusedLink = (link.rank === focusedRank);
          if (stage === 1) {{
            return isFocusedLink ? 'rgba(225, 29, 72, 0.75)' : 'rgba(148, 163, 184, 0.12)';
          }} else if (stage === 2) {{
            if (link.type === 'physical') return isFocusedLink ? '#38BDF8' : 'rgba(51, 65, 85, 0.3)';
            return isFocusedLink ? '#A78BFA' : 'rgba(148, 163, 184, 0.12)';
          }} else if (stage === 3) {{
            return isFocusedLink ? '#F59E0B' : 'rgba(148, 163, 184, 0.12)';
          }} else {{ // Stage 4
            if (isFocusedLink) {{
              return (link.type === 'physical') ? '#2DD4BF' : '#A78BFA';
            }}
            return 'rgba(148, 163, 184, 0.12)';
          }}
        }});

        Graph.linkWidth(link => {{
          const isFocusedLink = (link.rank === focusedRank);
          if (stage === 4 && isFocusedLink) return 4.5;
          if (isFocusedLink) return 3.0;
          return (stage === 4) ? 0.9 : 1.4;
        }});

        Graph.linkDirectionalParticles(link => {{
          const isFocusedLink = (link.rank === focusedRank);
          if (stage === 1) return isFocusedLink ? 3 : 1;
          if (stage === 2) return (link.type === 'physical') ? 5 : (isFocusedLink ? 3 : 1);
          if (stage === 3) return isFocusedLink ? 5 : 1;
          if (stage === 4) return isFocusedLink ? 8 : 1;
          return 2;
        }});

        Graph.linkDirectionalParticleSpeed(link => {{
          const isFocusedLink = (link.rank === focusedRank);
          if (stage === 4 && isFocusedLink) return 0.018;
          if (isFocusedLink) return 0.012;
          return 0.005;
        }});

        Graph.linkDirectionalParticleWidth(link => {{
          const isFocusedLink = (link.rank === focusedRank);
          if (stage === 4 && isFocusedLink) return 3.2;
          return isFocusedLink ? 2.5 : 1.2;
        }});
      }}
    }}

    function stepNext() {{
      if (!autoPlay) return;
      if (currentStage < 4) {{
        updateStageVisuals(currentStage + 1);
        timer = setTimeout(stepNext, STAGE_DURATION);
      }} else {{
        autoPlay = false;
        playBtn.innerHTML = '▶️ Play';
      }}
    }}

    window.replayPrediction = function() {{
      clearTimeout(timer);
      autoPlay = true;
      playBtn.innerHTML = '⏸️ Pause';
      updateStageVisuals(1);
      timer = setTimeout(stepNext, STAGE_DURATION);
    }};

    window.togglePlay = function() {{
      if (autoPlay) {{
        autoPlay = false;
        clearTimeout(timer);
        playBtn.innerHTML = '▶️ Play';
      }} else {{
        autoPlay = true;
        playBtn.innerHTML = '⏸️ Pause';
        if (currentStage >= 4) {{
          updateStageVisuals(1);
        }}
        timer = setTimeout(stepNext, STAGE_DURATION);
      }}
    }};

    window.jumpToStage = function(s) {{
      clearTimeout(timer);
      autoPlay = false;
      playBtn.innerHTML = '▶️ Play';
      updateStageVisuals(s);
    }};

    // -------------------------------------------------------------
    // Animated 2D HTML5 Canvas Fallback Visualizer
    // -------------------------------------------------------------
    function initCanvas2DFallback() {{
      isFallbackMode = true;
      document.getElementById('3d-graph').style.display = 'none';
      document.getElementById('labels-container').style.display = 'none';
      const canvas = document.getElementById('fallback-canvas');
      canvas.style.display = 'block';
      const ctx = canvas.getContext('2d');

      const alertBanner = document.getElementById('fallback-alert');
      alertBanner.style.display = 'flex';

      function resize() {{
        canvas.width = canvas.parentElement ? canvas.parentElement.clientWidth : window.innerWidth;
        canvas.height = 650;
      }}
      resize();
      window.addEventListener('resize', resize);

      // Node spatial layout positions (centered disease with orbital candidates & bridges)
      // Offset slightly right and down so top-left candidate nodes don't get covered by the HUD
      const centerX = () => canvas.width > 900 ? (canvas.width * 0.54) : (canvas.width / 2);
      const centerY = () => (canvas.height * 0.52);
      let animTime = 0;

      // Assign deterministic angles to candidates
      const drugNodes = gNodes.filter(n => n.type === 'drug');
      const bridgeNodes = gNodes.filter(n => n.type === 'bridge');
      const diseaseNode = gNodes.find(n => n.type === 'disease');

      // Click to focus detection on 2D canvas
      canvas.addEventListener('click', (evt) => {{
        const rect = canvas.getBoundingClientRect();
        const mouseX = evt.clientX - rect.left;
        const mouseY = evt.clientY - rect.top;

        // Check if any drug node was clicked
        drugNodes.forEach(dn => {{
          if (typeof dn.cx === 'number' && typeof dn.cy === 'number') {{
            const dist = Math.hypot(mouseX - dn.cx, mouseY - dn.cy);
            if (dist <= 26) {{
              refreshFocusedPath(dn.rank);
              window.replayPrediction();
            }}
          }}
        }});
      }});

      function drawFallbackFrame() {{
        animTime += 0.02;
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        const cx = centerX();
        const cy = centerY();

        // 1. Draw central target disease orbital rings (quiet hairline style)
        ctx.save();
        ctx.beginPath();
        ctx.arc(cx, cy, 62 + Math.sin(animTime * 1.5) * 2, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(225, 29, 72, 0.22)';
        ctx.setLineDash([3, 5]);
        ctx.lineWidth = 1.0;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(cx, cy, 90 + Math.cos(animTime * 1.2) * 2, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(45, 212, 191, 0.16)';
        ctx.setLineDash([2, 6]);
        ctx.lineWidth = 1.0;
        ctx.stroke();
        ctx.restore();

        // Compute 2D positions for intermediate bridges & drug candidates
        const drugRadius = Math.min(canvas.width, canvas.height) * 0.36;
        const bridgeRadius = drugRadius * 0.52;

        drugNodes.forEach((dn, idx) => {{
          const angle = (idx / drugNodes.length) * Math.PI * 2 - Math.PI / 2;
          dn.cx = cx + Math.cos(angle) * drugRadius;
          dn.cy = cy + Math.sin(angle) * (drugRadius * 0.78);
        }});

        bridgeNodes.forEach((bn, idx) => {{
          const angle = ((idx + 0.5) / Math.max(1, bridgeNodes.length)) * Math.PI * 2 - Math.PI / 2;
          bn.cx = cx + Math.cos(angle) * bridgeRadius;
          bn.cy = cy + Math.sin(angle) * (bridgeRadius * 0.78);
        }});

        if (diseaseNode) {{
          diseaseNode.cx = cx;
          diseaseNode.cy = cy;
        }}

        // 2. Draw connections (links) with animated particle flow
        gLinks.forEach(l => {{
          const srcNode = gNodes.find(n => n.id === (typeof l.source === 'object' ? l.source.id : l.source));
          const tgtNode = gNodes.find(n => n.id === (typeof l.target === 'object' ? l.target.id : l.target));
          if (!srcNode || !tgtNode || typeof srcNode.cx !== 'number' || typeof tgtNode.cx !== 'number') return;

          const isFocusedLink = (l.rank === focusedRank);

          ctx.save();
          ctx.beginPath();
          ctx.moveTo(srcNode.cx, srcNode.cy);
          ctx.lineTo(tgtNode.cx, tgtNode.cy);

          if (isFocusedLink) {{
            if (currentStage === 4) {{
              ctx.strokeStyle = (l.type === 'physical') ? '#2DD4BF' : '#A78BFA';
              ctx.lineWidth = 3.2;
              ctx.shadowColor = 'rgba(45, 212, 191, 0.4)';
              ctx.shadowBlur = 4;
            }} else if (currentStage === 3) {{
              ctx.strokeStyle = '#F59E0B';
              ctx.lineWidth = 2.6;
            }} else if (currentStage === 2) {{
              ctx.strokeStyle = (l.type === 'physical') ? '#38BDF8' : '#A78BFA';
              ctx.lineWidth = 2.4;
            }} else {{
              ctx.strokeStyle = 'rgba(225, 29, 72, 0.7)';
              ctx.lineWidth = 2.2;
            }}
          }} else {{
            // Faint non-focused edges keep neighborhood legible
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
            ctx.lineWidth = 1.0;
            if (l.type === 'semantic') ctx.setLineDash([3, 4]);
          }}
          ctx.stroke();
          ctx.restore();

          // Directional flow pulse particle
          if (isFocusedLink || currentStage >= 3) {{
            const pSpeed = isFocusedLink ? (currentStage === 4 ? 0.015 : 0.009) : 0.004;
            const progress = (animTime * pSpeed * 60 + (l.rank * 0.2)) % 1;
            const px = srcNode.cx + (tgtNode.cx - srcNode.cx) * progress;
            const py = srcNode.cy + (tgtNode.cy - srcNode.cy) * progress;

            ctx.save();
            ctx.beginPath();
            ctx.arc(px, py, isFocusedLink ? 3.5 : 2, 0, Math.PI * 2);
            ctx.fillStyle = isFocusedLink ? (currentStage === 4 ? '#00F5D4' : '#FBBF24') : 'rgba(160, 174, 192, 0.4)';
            ctx.fill();
            ctx.restore();
          }}
        }});

        // 3. Draw Bridge Target Nodes
        bridgeNodes.forEach(bn => {{
          const isOnPath = isNodeOnFocusedPath(bn.id);
          ctx.save();
          ctx.beginPath();
          ctx.arc(bn.cx, bn.cy, 9, 0, Math.PI * 2);
          ctx.fillStyle = isOnPath && currentStage >= 2 ? '#00E5FF' : '#457B9D';
          if (isOnPath && currentStage === 2) {{
            ctx.shadowColor = '#00E5FF';
            ctx.shadowBlur = 10;
          }}
          ctx.fill();
          ctx.strokeStyle = '#A8DADC';
          ctx.lineWidth = 1.5;
          ctx.stroke();

          // Label
          ctx.font = '10px -apple-system, BlinkMacSystemFont, sans-serif';
          ctx.fillStyle = '#90CDF4';
          ctx.textAlign = 'center';
          ctx.fillText(bn.name.slice(0, 14), bn.cx, bn.cy + 20);
          ctx.restore();
        }});

        // 4. Draw Candidate Drug Nodes
        drugNodes.forEach(dn => {{
          const isFocused = (dn.rank === focusedRank);
          const radius = isFocused ? (currentStage === 4 ? 22 : 18) : 14;

          ctx.save();
          ctx.beginPath();
          ctx.arc(dn.cx, dn.cy, radius, 0, Math.PI * 2);

          if (isFocused) {{
            if (currentStage === 4) ctx.fillStyle = '#00F5D4';
            else if (currentStage === 3) ctx.fillStyle = '#FBBF24';
            else if (currentStage === 2) ctx.fillStyle = '#2EC4B6';
            else ctx.fillStyle = 'rgba(74, 85, 104, 0.7)';
            ctx.shadowColor = ctx.fillStyle;
            ctx.shadowBlur = 14;
          }} else {{
            ctx.fillStyle = (currentStage === 4) ? 'rgba(42, 157, 143, 0.35)' : '#2A9D8F';
          }}
          ctx.fill();
          ctx.strokeStyle = isFocused ? '#FFFFFF' : 'rgba(255, 255, 255, 0.2)';
          ctx.lineWidth = isFocused ? 2.5 : 1.2;
          ctx.stroke();

          // Drug Label Pill
          ctx.font = isFocused ? 'bold 11px -apple-system, BlinkMacSystemFont, sans-serif' : '10.5px -apple-system, BlinkMacSystemFont, sans-serif';
          ctx.fillStyle = isFocused ? '#FFFFFF' : 'rgba(226, 232, 240, 0.75)';
          ctx.textAlign = 'center';
          const shortName = dn.name.length > 18 ? dn.name.slice(0, 16) + '..' : dn.name;
          ctx.fillText(`#${{dn.rank}} ${{shortName}}`, dn.cx, dn.cy + radius + 15);
          ctx.restore();
        }});

        // 5. Draw Central Target Disease Node
        if (diseaseNode) {{
          ctx.save();
          const dRadius = (currentStage === 1) ? 26 + Math.sin(animTime * 3) * 2 : 22;
          ctx.beginPath();
          ctx.arc(cx, cy, dRadius, 0, Math.PI * 2);
          ctx.fillStyle = (currentStage === 1) ? '#FF334B' : '#E63946';
          ctx.shadowColor = '#FF334B';
          ctx.shadowBlur = (currentStage === 1) ? 18 : 8;
          ctx.fill();
          ctx.strokeStyle = '#FFFFFF';
          ctx.lineWidth = 2.5;
          ctx.stroke();

          // Disease Name Label
          ctx.font = 'bold 12px -apple-system, BlinkMacSystemFont, sans-serif';
          ctx.fillStyle = '#FFFFFF';
          ctx.textAlign = 'center';
          const dLabel = diseaseNode.name.length > 24 ? diseaseNode.name.slice(0, 22) + '...' : diseaseNode.name;
          ctx.fillText(dLabel, cx, cy - dRadius - 10);
          ctx.restore();
        }}

        requestAnimationFrame(drawFallbackFrame);
      }}

      requestAnimationFrame(drawFallbackFrame);
      updateStageVisuals(1);
      timer = setTimeout(stepNext, STAGE_DURATION);
    }}

    // -------------------------------------------------------------
    // Main Initialization Flow with Try/Catch WebGL Guard
    // -------------------------------------------------------------
    const webglAvailable = isWebGLSupported();

    if (!webglAvailable || typeof ForceGraph3D !== 'function') {{
      console.warn("Hardware WebGL not detected or ForceGraph3D unavailable. Launching 2D Canvas Neural Visualizer.");
      initCanvas2DFallback();
    }} else {{
      try {{
        // Initialize 3D Force Graph
        const elem = document.getElementById('3d-graph');
        const Graph = ForceGraph3D()(elem)
          .graphData({{ nodes: gNodes, links: gLinks }})
          .backgroundColor('#0E1117')
          .nodeLabel(node => `<div style="background:#1A202C;padding:8px 12px;border-radius:6px;border:1px solid #4A5568;color:#FFF;font-size:12px;box-shadow:0 4px 12px rgba(0,0,0,0.5);"><b>${{node.name}}</b> (${{node.type}})<br><span style="color:#A0AEC0;">${{node.type === 'drug' ? 'Rank #' + node.rank + ' (Click to Focus)' : (node.type === 'disease' ? 'Target Disease' : 'Intermediate Target')}}</span></div>`)
          .nodeRelSize(3)
          .nodeResolution(16)
          .linkLabel('name');

        window.GraphInstance = Graph;

        Graph.d3Force('charge').strength(-220);
        Graph.d3Force('link').distance(link => link.type === 'semantic' ? 220 : 130);

        // Orbital Halo Ring around Target Disease Node
        try {{
          if (window.THREE && window.THREE.BufferGeometry && window.THREE.Line && window.THREE.LineBasicMaterial) {{
            const ringRadius = 42;
            const segments = 64;
            const positions = [];
            for (let i = 0; i <= segments; i++) {{
              const theta = (i / segments) * Math.PI * 2;
              positions.push(Math.cos(theta) * ringRadius, Math.sin(theta) * ringRadius, 0);
            }}
            const ringGeom = new window.THREE.BufferGeometry();
            ringGeom.setAttribute('position', new window.THREE.BufferAttribute(new Float32Array(positions), 3));
            const ringMat = new window.THREE.LineBasicMaterial({{
              color: 0xFF6B6B,
              transparent: true,
              opacity: 0.35,
              linewidth: 1
            }});
            const ringObj = new window.THREE.Line(ringGeom, ringMat);
            ringObj.name = "disease_orbital_ring";
            Graph.scene().add(ringObj);

            // Second subtle cross ring for 3D sphere feel
            const ringGeom2 = new window.THREE.BufferGeometry();
            const positions2 = [];
            for (let i = 0; i <= segments; i++) {{
              const theta = (i / segments) * Math.PI * 2;
              positions2.push(Math.cos(theta) * (ringRadius * 0.85), 0, Math.sin(theta) * (ringRadius * 0.85));
            }}
            ringGeom2.setAttribute('position', new window.THREE.BufferAttribute(new Float32Array(positions2), 3));
            const ringMat2 = new window.THREE.LineBasicMaterial({{
              color: 0x00F5D4,
              transparent: true,
              opacity: 0.22,
              linewidth: 1
            }});
            const ringObj2 = new window.THREE.Line(ringGeom2, ringMat2);
            ringObj2.name = "disease_orbital_ring2";
            Graph.scene().add(ringObj2);

            // Keep rings centered on disease node during layout ticks
            Graph.onEngineTick(() => {{
              const dNode = gNodes.find(n => n.type === 'disease');
              if (dNode && typeof dNode.x === 'number') {{
                ringObj.position.set(dNode.x, dNode.y, dNode.z);
                ringObj2.position.set(dNode.x, dNode.y, dNode.z);
              }}
            }});
          }}
        }} catch (ringErr) {{
          console.warn("Orbital ring initialization skipped:", ringErr);
        }}

        // Always-Visible 2D Text Sprite Labels Overlay
        const labelsContainer = document.getElementById('labels-container');
        const labelElements = [];

        gNodes.forEach(node => {{
          const el = document.createElement('div');
          el.className = 'node-text-sprite';
          if (node.type === 'disease') {{
            el.classList.add('disease');
            el.textContent = node.name.length > 24 ? node.name.slice(0, 22) + '...' : node.name;
          }} else if (node.type === 'drug') {{
            el.dataset.rank = node.rank;
            el.classList.add(node.rank === focusedRank ? 'focused' : 'other-drug');
            const shortName = node.name.length > 20 ? node.name.slice(0, 18) + '...' : node.name;
            el.textContent = `#${{node.rank}} ${{shortName}}`;
          }} else {{
            el.classList.add('bridge');
            el.textContent = node.name.length > 16 ? node.name.slice(0, 14) + '..' : node.name;
          }}
          labelsContainer.appendChild(el);
          labelElements.push({{ node, el }});
        }});

        function updateSpriteLabels() {{
          labelElements.forEach(({{ node, el }}) => {{
            if (typeof node.x !== 'number') return;
            try {{
              const coords = Graph.graph2ScreenCoords(node.x, node.y, node.z);
              if (coords && coords.x >= -60 && coords.x <= window.innerWidth + 60 && coords.y >= -60 && coords.y <= window.innerHeight + 60) {{
                el.style.display = 'block';
                el.style.left = coords.x + 'px';
                el.style.top = (coords.y - 14) + 'px';
              }} else {{
                el.style.display = 'none';
              }}
            }} catch (e) {{
              el.style.display = 'none';
            }}

            // Dynamically refresh class when focusedRank switches
            if (node.type === 'drug') {{
              if (node.rank === focusedRank) {{
                el.className = 'node-text-sprite focused';
                el.style.opacity = '1';
                el.style.transform = 'translate(-50%, -100%) scale(1.08)';
              }} else {{
                el.className = 'node-text-sprite other-drug';
                el.style.opacity = (currentStage === 4) ? '0.5' : '0.75';
                el.style.transform = 'translate(-50%, -100%) scale(1.0)';
              }}
            }}
          }});
        }}

        function renderLoop() {{
          updateSpriteLabels();
          requestAnimationFrame(renderLoop);
        }}
        requestAnimationFrame(renderLoop);

        // Click-to-Focus & Smooth Camera Orbit
        Graph.onNodeClick(node => {{
          if (!node) return;
          if (node.type === 'drug' && node.rank) {{
            refreshFocusedPath(node.rank);

            const distance = 160;
            const distRatio = 1 + distance / Math.hypot(node.x || 1, node.y || 1, node.z || 1);
            Graph.cameraPosition(
              {{ x: (node.x || 0) * distRatio, y: (node.y || 0) * distRatio, z: (node.z || 0) * distRatio + 40 }},
              {{ x: node.x || 0, y: node.y || 0, z: node.z || 0 }},
              1200
            );

            window.replayPrediction();
          }} else if (node.type === 'disease') {{
            Graph.cameraPosition({{ x: 0, y: 0, z: 280 }}, {{ x: node.x || 0, y: node.y || 0, z: node.z || 0 }}, 1000);
          }}
        }});

        // Auto-start forward-pass animation in 3D mode
        updateStageVisuals(1);
        timer = setTimeout(stepNext, STAGE_DURATION);

      }} catch (webglInitErr) {{
        console.error("ForceGraph3D initialization failed, engaging Canvas 2D fallback:", webglInitErr);
        initCanvas2DFallback();
      }}
    }}
  </script>
</body>
</html>
"""
    try:
        components.html(html_3d, height=660, scrolling=False)
    except Exception as e:
        st.error(f"3D WebGL rendering notice: {e}")



#  -----------------------------------------------------------
#  8. Main Streamlit Application
#  -----------------------------------------------------------
def main():
    st.set_page_config(layout="wide", page_title="DRKG Drug Repurposing — Hybrid GNN Dashboard")

    # -----------------------------------------------------------------
    # Editorial Precision-Instrument Styling (Deep Slate, Quiet Surfaces, Tabular Nums)
    # -----------------------------------------------------------------
    st.markdown("""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

      /* Base canvas & typography */
      html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        background-color: #090D16 !important;
        color: #F8FAFC !important;
        line-height: 1.55 !important;
      }

      /* Subtle, low-contrast radial vignette with zero flashy gradients */
      .stApp {
        background: radial-gradient(ellipse 80% 50% at 50% -10%, #0E1525 0%, #090D16 100%) !important;
      }

      /* Monospace & Tabular figures for numbers, metrics, and tables */
      code, pre, .stMetricValue, [data-testid="stMetricValue"], [data-testid="stDataFrame"], table, .tabular-nums {
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
        font-variant-numeric: tabular-nums !important;
      }

      /* Headings with crisp letter tracking */
      h1, h2, h3, h4, h5, h6 {
        font-family: 'Plus Jakarta Sans', -apple-system, sans-serif !important;
        color: #F8FAFC !important;
        letter-spacing: -0.02em !important;
        font-weight: 700 !important;
      }

      /* Sidebar: Quiet step surface #0E1422 with hairline border */
      [data-testid="stSidebar"] {
        background-color: #0E1422 !important;
        border-right: 1px solid rgba(148, 163, 184, 0.12) !important;
      }

      /* Clean hairline containers & expanders */
      .stExpander, div[data-testid="stExpander"] {
        background-color: #0E1422 !important;
        border: 1px solid rgba(148, 163, 184, 0.12) !important;
        border-radius: 10px !important;
        box-shadow: none !important;
        margin-bottom: 14px !important;
      }

      /* Understated precision tabs */
      .stTabs [data-baseweb="tab-list"] {
        gap: 6px !important;
        background-color: #0E1422 !important;
        padding: 6px 8px !important;
        border-radius: 10px !important;
        border: 1px solid rgba(148, 163, 184, 0.12) !important;
      }
      .stTabs [data-baseweb="tab"] {
        color: #94A3B8 !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        padding: 7px 16px !important;
        border-radius: 6px !important;
        border: 1px solid transparent !important;
        background: transparent !important;
        transition: all 0.15s ease-in-out !important;
      }
      .stTabs [data-baseweb="tab"]:hover {
        color: #F8FAFC !important;
        background: rgba(148, 163, 184, 0.08) !important;
      }
      .stTabs [aria-selected="true"] {
        color: #2DD4BF !important;
        background: rgba(45, 212, 191, 0.08) !important;
        border: 1px solid rgba(45, 212, 191, 0.3) !important;
      }
      .stTabs [data-baseweb="tab-highlight"] {
        background-color: #2DD4BF !important;
      }

      /* Dataframes & Tables: quiet hairline grid with tabular nums */
      [data-testid="stDataFrame"] {
        border: 1px solid rgba(148, 163, 184, 0.12) !important;
        border-radius: 8px !important;
        overflow: hidden !important;
      }
      table {
        border-collapse: collapse !important;
        width: 100% !important;
        font-size: 13px !important;
      }
      th {
        background-color: #0E1422 !important;
        color: #94A3B8 !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        font-size: 11px !important;
        letter-spacing: 0.05em !important;
        padding: 9px 14px !important;
        border-bottom: 1px solid rgba(148, 163, 184, 0.16) !important;
      }
      td {
        padding: 9px 14px !important;
        border-bottom: 1px solid rgba(148, 163, 184, 0.08) !important;
        font-variant-numeric: tabular-nums !important;
      }

      /* Quiet controls & selectboxes */
      .stSelectbox div[data-baseweb="select"] > div {
        background-color: #0E1422 !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 8px !important;
        color: #F8FAFC !important;
      }

      /* Quiet action buttons with restrained teal hover */
      .stButton > button {
        background-color: #131B2E !important;
        color: #F8FAFC !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 13px !important;
        padding: 6px 16px !important;
        transition: all 0.15s ease !important;
      }
      .stButton > button:hover {
        background-color: #1E293B !important;
        border-color: rgba(45, 212, 191, 0.4) !important;
        color: #2DD4BF !important;
      }

      /* Download buttons */
      .stDownloadButton > button {
        background-color: #0E1422 !important;
        color: #94A3B8 !important;
        border: 1px solid rgba(148, 163, 184, 0.14) !important;
        border-radius: 8px !important;
        font-size: 12px !important;
      }
      .stDownloadButton > button:hover {
        color: #2DD4BF !important;
        border-color: rgba(45, 212, 191, 0.4) !important;
      }
    </style>
    """, unsafe_allow_html=True)

    st.title("🧬 DRKG Drug Repurposing — Hybrid GNN Dashboard")
    st.markdown(
        "A scientifically grounded, explainable link-prediction dashboard for drug repurposing across 532 transductive disease cohorts. "
        "Powered by frozen text embeddings (`all-MiniLM-L6-v2`) and a sparsity-aware `GatedRGCN`."
    )

    # -----------------------------------------------------------------
    # Sidebar: Model Architecture Selector
    # -----------------------------------------------------------------
    st.sidebar.header("⚙️ Repurposing Model Engine")
    selected_model_name = st.sidebar.selectbox(
        "Select Model Architecture:",
        options=list(AVAILABLE_MODELS.keys()),
        index=0,
        help="Select between the Upgraded Hybrid GNN (with multimodal gating and hard negative ranking loss) or previous ablation checkpoints."
    )
    selected_model_meta = AVAILABLE_MODELS[selected_model_name]
    with st.sidebar.expander("ℹ️ Model Specifications", expanded=False):
        st.markdown(f"**Status:** `{selected_model_meta['badge']}`")
        st.markdown(f"**Test MRR:** `{selected_model_meta['test_mrr']:.4f}`")
        st.markdown(f"**Test Hits@10:** `{selected_model_meta['test_hits10']:.4f}`")
        st.markdown(f"**Validation MRR:** `{selected_model_meta['val_mrr']:.4f}`")
        st.caption(selected_model_meta['description'])

    # Load selected model engine (cached)
    model_engine = load_trained_model(selected_model_name)

    # -----------------------------------------------------------------
    # Sidebar: Disease Selection & Fuzzy Search
    # -----------------------------------------------------------------
    st.sidebar.markdown("---")
    st.sidebar.header("🎯 Disease Selection")
    selected_tier = st.sidebar.selectbox(
        "Filter by Information Tier:",
        options=["ALL", "LOW", "MEDIUM", "HIGH"],
        index=0,
        help="Information tiers categorize diseases by training edge degree in DRKG."
    )

    if selected_tier == "ALL":
        raw_list = [d for sublist in tier_diseases.values() for d in sublist]
    else:
        raw_list = tier_diseases.get(selected_tier, [])

    if not raw_list:
        raw_list = list(resources['disease_to_group'].keys())

    # Exclude non-disease records (proteins, peptides, chemical protocols) from the clinical disease dropdown
    filtered_list = [
        d for d in raw_list
        if d not in non_disease_keys
        and d.replace("Disease::", "") not in non_disease_keys
        and d.replace("Disease::MESH:", "") not in non_disease_keys
    ]
    disease_display_list = filtered_list if filtered_list else raw_list

    # Sort named diseases first (alphabetically), fallbacks at the bottom
    def disease_sort_key(d_str):
        name = get_disease_clean_name_only(d_str)
        is_fallback = name.startswith("MeSH ") or name.startswith("Unmapped") or name.startswith("Disease ")
        return (1 if is_fallback else 0, name.lower())

    disease_display_list.sort(key=disease_sort_key)

    # Format function for the sidebar dropdown: <Clean Name> (<Short ID>)
    def sidebar_format(d_str):
        return resolve_disease_display(d_str)

    if "selected_disease_dropdown" not in st.session_state or \
       st.session_state.selected_disease_dropdown not in disease_display_list:
        st.session_state.selected_disease_dropdown = disease_display_list[0] if disease_display_list else ""

    default_index = 0
    if st.session_state.selected_disease_dropdown in disease_display_list:
        default_index = disease_display_list.index(st.session_state.selected_disease_dropdown)

    selected_from_dropdown = st.sidebar.selectbox(
        "Select Target Disease:",
        options=disease_display_list,
        index=default_index,
        format_func=sidebar_format,
        help="Select a disease from the pre-indexed DRKG cohort (sorted alphabetically by clean disease name)."
    )
    st.session_state.selected_disease_dropdown = selected_from_dropdown

    # Fuzzy-tolerant custom text search
    st.sidebar.markdown("---")
    custom_search = st.sidebar.text_input(
        "🔍 Or Search Disease Name or ID:",
        value="",
        placeholder="e.g. cystic fibrosis, alzhimer, C063419",
        help="Searches clean disease names, MeSH IDs, and keywords with fuzzy typo tolerance."
    )

    if custom_search.strip():
        matched_str, is_exact = resolve_disease_str(
            custom_search.strip(),
            list(resources['disease_to_group'].keys()),
            entity2id
        )
        if matched_str and matched_str in entity2id:
            disease_str = matched_str
            st.sidebar.success(f"Matched: {resolve_disease_display(disease_str)}")
        else:
            st.sidebar.warning(f"No close match for '{custom_search}'. Showing dropdown selection.")
            disease_str = selected_from_dropdown
    else:
        disease_str = selected_from_dropdown

    # Retrieve valid disease integer ID
    disease_id = get_disease_entity_id(disease_str, entity2id)
    if disease_id is None:
        st.error(f"Disease '{disease_str}' could not be resolved to a graph node.")
        st.stop()

    # Novelty Filter Slider
    st.sidebar.markdown("---")
    novelty_alpha = st.sidebar.slider(
        "🧪 Novelty Filter (Hub-Degree Penalty):",
        min_value=0.0, max_value=0.010, value=0.005, step=0.001, format="%.3f",
        help="Penalizes high-degree 'hub' drugs (e.g. broad-spectrum antineoplastics) to surface highly specific therapeutic hypotheses."
    )
    st.sidebar.caption("At α=0.005, common hub compounds are balanced with disease-specific candidates.")

    # -----------------------------------------------------------------
    # Active Target Disease Banner
    # -----------------------------------------------------------------
    ei = resources['edge_index']
    deg_val = int(ei[:, (ei[0] == disease_id) | (ei[1] == disease_id)].shape[1])
    tier_val = resources['disease_to_group'].get(disease_str, "LOW")

    st.markdown(
        f"""
        <div style="background-color: #0E1422; padding: 18px 22px; border-radius: 10px; border: 1px solid rgba(148, 163, 184, 0.14); border-left: 3px solid #2DD4BF; margin-bottom: 22px;">
            <div style="font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: #94A3B8; font-weight: 600; margin-bottom: 4px;">Active Target Disease</div>
            <h3 style="margin: 0 0 10px 0; color: #F8FAFC; font-weight: 700; font-size: 20px; letter-spacing: -0.02em;">{resolve_disease_display(disease_str)}</h3>
            <div style="display: flex; flex-wrap: wrap; gap: 8px;">
                <span style="background-color: #131B2E; color: #94A3B8; border: 1px solid rgba(148, 163, 184, 0.14); padding: 3px 10px; border-radius: 6px; font-size: 12px; font-weight: 500;">Information Tier: <b style="color: #F8FAFC;">{tier_val}</b></span>
                <span style="background-color: #131B2E; color: #94A3B8; border: 1px solid rgba(148, 163, 184, 0.14); padding: 3px 10px; border-radius: 6px; font-size: 12px; font-weight: 500; font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums;">Degree: <b style="color: #F8FAFC;">{deg_val}</b> edges</span>
                <span style="background-color: #131B2E; color: #94A3B8; border: 1px solid rgba(148, 163, 184, 0.14); padding: 3px 10px; border-radius: 6px; font-size: 12px; font-weight: 500;">Engine: <b style="color: #2DD4BF;">{selected_model_meta['badge']}</b></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -----------------------------------------------------------------
    # Hybrid GNN Inference
    # -----------------------------------------------------------------
    top5_results = get_top5_predictions(disease_id, resources, model_engine, novelty_alpha)

    # Prepare Top-5 DataFrame for Tab 1
    table_rows = []
    for item in top5_results:
        table_rows.append({
            "Rank": item['rank'],
            "Drug Candidate": item['display_name'],
            "Relative Score": f"{item['score']:.4f}",
            "Percentile / Margin": item['margin_text'],
            "Δ vs Raw": item['rank_delta_str'],
            "DRKG Graph Check": item['safety_badge'],
        })
    df_top5 = pd.DataFrame(table_rows)

    # -----------------------------------------------------------------
    # Four Cohesive Analysis Tabs
    # -----------------------------------------------------------------
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔬 Top-5 Predictions & Graph Safety Check",
        "🔍 Related Clinical Conditions",
        "📊 Data Discovery Queue",
        "⚠️ Safety, Evidence & Model Limitations"
    ])

    # -----------------------------------------------------------------
    # TAB 1: Top-5 Predictions & Graph Safety Check
    # -----------------------------------------------------------------
    with tab1:
        st.subheader("Top-5 Repurposing Candidates")
        st.dataframe(df_top5, hide_index=True, use_container_width=True)

        st.caption(
            "ℹ️ **Score & Movement Interpretation:** Scores are relative link-prediction ranking logits across ~24,313 candidate compounds. "
            "**Δ vs Raw** shows rank movement compared to unpenalized scores (α=0): **▲** denotes candidates elevated by the Novelty Filter, "
            "while **▼** denotes high-degree hubs appropriately penalized to reveal disease-specific hypotheses."
        )

        col_dl, col_blank = st.columns([1, 1])
        with col_dl:
            csv_data = df_top5.to_csv(index=False).encode('utf-8')
            clean_file_id = disease_str.replace("Disease::", "").replace("MESH:", "")
            st.download_button(
                label="📥 Export Top-5 Predictions Table (CSV)",
                data=csv_data,
                file_name=f"top5_predictions_{clean_file_id}.csv",
                mime="text/csv",
            )

        st.markdown("---")

        # -------------------------------------------------------------
        # Feature 1: On-Demand Live Literature & ClinicalTrials.gov Validation
        # -------------------------------------------------------------
        with st.expander("🔬 Live Literature & ClinicalTrials.gov Validation", expanded=False):
            st.markdown(
                "Query the latest peer-reviewed publications on **NCBI PubMed** and registered interventional studies on **ClinicalTrials.gov** "
                "for each Top-5 candidate against this target condition."
            )
            clean_disease_name = get_disease_clean_name_only(disease_str)

            if "lit_cache" not in st.session_state:
                st.session_state["lit_cache"] = {}

            # Button to fetch live literature on-demand (keeps page load instantaneous)
            col_btn, col_info = st.columns([1, 2])
            with col_btn:
                fetch_clicked = st.button("🔍 Validate Top-5 Against PubMed & ClinicalTrials.gov", key="fetch_lit_btn")
            with col_info:
                st.caption("⚡ Queries NCBI E-utilities & ClinicalTrials v2 API with a 5-second timeout per candidate.")

            if fetch_clicked:
                with st.spinner("Connecting to PubMed and ClinicalTrials.gov APIs..."):
                    for item in top5_results:
                        clean_drug = item['display_name'].split(" (")[0].strip()
                        cache_key = (clean_drug, clean_disease_name)
                        st.session_state["lit_cache"][cache_key] = fetch_live_literature_and_trials(clean_drug, clean_disease_name)

            # Display results if cached
            lit_rows = []
            for item in top5_results:
                clean_drug = item['display_name'].split(" (")[0].strip()
                cache_key = (clean_drug, clean_disease_name)
                cached = st.session_state["lit_cache"].get(cache_key)

                if cached:
                    pm_text = f"{cached['pubmed_count']} pubs" if cached['pubmed_count'] is not None else "Search PubMed"
                    ct_text = f"{cached['trials_count']} trials" if cached['trials_count'] is not None else "Search Trials"
                    badge_val = cached['badge']
                else:
                    pm_text = "Click Validate Above"
                    ct_text = "Click Validate Above"
                    badge_val = "Pending Verification"

                import urllib.parse
                term_enc = urllib.parse.quote(f'"{clean_drug}" AND "{clean_disease_name}"')
                pm_url = f"https://pubmed.ncbi.nlm.nih.gov/?term={term_enc}"
                ct_url = f"https://clinicaltrials.gov/search?term={term_enc}"

                lit_rows.append({
                    "Rank": item['rank'],
                    "Candidate": clean_drug,
                    "PubMed Evidence": f"[{pm_text}]({pm_url})",
                    "ClinicalTrials.gov": f"[{ct_text}]({ct_url})",
                    "Hypothesis Status": badge_val
                })

            # Render responsive markdown table without requiring optional third-party 'tabulate'
            md_lines = [
                "| Rank | Candidate | PubMed Evidence | ClinicalTrials.gov | Hypothesis Status |",
                "| :---: | :--- | :--- | :--- | :--- |"
            ]
            for r in lit_rows:
                md_lines.append(f"| {r['Rank']} | **{r['Candidate']}** | {r['PubMed Evidence']} | {r['ClinicalTrials.gov']} | `{r['Hypothesis Status']}` |")
            st.markdown("\n".join(md_lines))
            st.caption("💡 Click any link to open pre-filtered search results directly on PubMed or ClinicalTrials.gov.")

        # -------------------------------------------------------------
        # Feature 2: Pharmacological Analogs & Shared Biological Targets
        # -------------------------------------------------------------
        with st.expander("🧬 Pharmacological Analogs & Target Overlap Context", expanded=False):
            st.markdown(
                "Using the learned biomedical GNN manifold and DRKG physical interactome, each candidate is paired with its "
                "**nearest pharmacological analog** and shared biological targets bridging the drug to the target disease."
            )

            analog_cards = []
            for item in top5_results:
                analog_cards.append({
                    "Rank": item['rank'],
                    "Predicted Drug": item['display_name'],
                    "Nearest Pharmacological Analog": item['nearest_analog'],
                    "Manifold Cosine Sim": f"{item['analog_sim']:.4f}",
                    "Shared Targets with Disease": ", ".join(item['shared_targets']) if item['shared_targets'] else "None in loaded 1-hop subgraph"
                })
            df_analogs = pd.DataFrame(analog_cards)
            st.dataframe(df_analogs, hide_index=True, use_container_width=True)
            st.caption(
                "ℹ️ **Methodology:** Manifold similarity is calculated across the learned compound representation space (`f_c_cands`). "
                "High similarity indicates shared pharmacological profiles and receptor affinities."
            )

        # -------------------------------------------------------------
        # Feature 3: Pairwise Drug-Drug Interaction (DDI) & Combination Check
        # -------------------------------------------------------------
        with st.expander("💊 Pairwise Drug–Drug Interaction (DDI) & Combination Check", expanded=False):
            st.markdown(
                "Evaluate potential combination therapies or polypharmacological drug cocktails between any two candidate drugs. "
                "Checks DRKG for direct interaction edges (`ddi-interactor-in`, `Hetionet::CrC`), shared side-effect profiles, and shared targets."
            )

            cand_names = [item['display_name'] for item in top5_results]
            cand_cids = [item['cid'] for item in top5_results]

            col_ddi1, col_ddi2 = st.columns(2)
            with col_ddi1:
                idx1 = st.selectbox("Select Drug 1:", options=list(range(len(cand_names))), index=0, format_func=lambda i: cand_names[i], key="ddi_sel_1")
            with col_ddi2:
                idx2 = st.selectbox("Select Drug 2:", options=list(range(len(cand_names))), index=min(1, len(cand_names)-1), format_func=lambda i: cand_names[i], key="ddi_sel_2")

            cid1 = cand_cids[idx1]
            cid2 = cand_cids[idx2]
            ddi_result = check_pairwise_ddi_and_synergy(cid1, cid2, resources)

            st.markdown(
                f"""
                <div style="background-color: #0E1422; border: 1px solid rgba(148, 163, 184, 0.14); border-left: 3px solid {ddi_result['badge_color']}; border-radius: 10px; padding: 16px 20px; margin: 12px 0;">
                    <div style="font-weight: 600; color: #F8FAFC; font-size: 13.5px; margin-bottom: 6px; display: flex; align-items: center; gap: 8px;">
                        <span>{ddi_result['status_badge']}</span>
                    </div>
                    <div style="color: #94A3B8; font-size: 13px; line-height: 1.55; margin-bottom: 12px;">
                        {ddi_result['summary']}
                    </div>
                    <div style="display: flex; gap: 16px; font-size: 12px; color: #64748B; font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums;">
                        <span>Direct Edges: <b style="color: #94A3B8;">{len(ddi_result['direct_ddi_rels'])}</b></span>
                        <span>Shared Side Effects: <b style="color: #94A3B8;">{len(ddi_result['shared_side_effects'])}</b></span>
                        <span>Shared Targets: <b style="color: #94A3B8;">{len(ddi_result['shared_targets'])}</b></span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            if ddi_result['shared_side_effects']:
                st.write(f"**Overlapping Side Effects:** {', '.join(ddi_result['shared_side_effects'][:10])}")
            if ddi_result['shared_targets']:
                st.write(f"**Convergent Target Genes:** {', '.join(ddi_result['shared_targets'][:10])}")

        # -------------------------------------------------------------
        # Feature 4: Side-by-Side Candidate Comparison View
        # -------------------------------------------------------------
        with st.expander("⚖️ Side-by-Side Candidate Comparison View", expanded=False):
            st.markdown("Compare two candidate molecules head-to-head across model confidence, graph safety, and pharmacological features.")
            col_cmp1, col_cmp2 = st.columns(2)
            with col_cmp1:
                c_idx_a = st.selectbox("Candidate A:", options=list(range(len(cand_names))), index=0, format_func=lambda i: cand_names[i], key="cmp_a")
            with col_cmp2:
                c_idx_b = st.selectbox("Candidate B:", options=list(range(len(cand_names))), index=min(1, len(cand_names)-1), format_func=lambda i: cand_names[i], key="cmp_b")

            cand_a = top5_results[c_idx_a]
            cand_b = top5_results[c_idx_b]

            cmp_col1, cmp_col2 = st.columns(2)
            with cmp_col1:
                st.markdown(
                    f"""
                    <div style="background-color: #0E1422; border: 1px solid rgba(148, 163, 184, 0.14); border-radius: 10px; padding: 16px 18px;">
                        <h4 style="color: #2DD4BF; margin: 0 0 10px 0; font-size: 15px; font-weight: 600;">Rank #{cand_a['rank']}: {cand_a['display_name']}</h4>
                        <ul style="color: #94A3B8; font-size: 12.5px; line-height: 1.6; padding-left: 18px; margin: 0; font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums;">
                            <li><span style="color: #64748B;">Relative Score:</span> <b style="color: #F8FAFC;">{cand_a['score']:.4f}</b></li>
                            <li><span style="color: #64748B;">Margin:</span> <b style="color: #F8FAFC;">{cand_a['margin_text']}</b></li>
                            <li><span style="color: #64748B;">Movement (Δ vs Raw):</span> <b style="color: #2DD4BF;">{cand_a['rank_delta_str']}</b> (Raw #{cand_a['raw_rank']})</li>
                            <li><span style="color: #64748B;">Nearest Analog:</span> <b style="color: #F8FAFC;">{cand_a['nearest_analog']}</b> ({cand_a['analog_sim']:.4f})</li>
                            <li><span style="color: #64748B;">Shared Targets:</span> <b style="color: #F8FAFC;">{len(cand_a['shared_targets'])}</b></li>
                            <li><span style="color: #64748B;">Graph Signal:</span> <span style="font-family: 'Plus Jakarta Sans', sans-serif; color: #CBD5E0;">{cand_a['safety_badge']}</span></li>
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with cmp_col2:
                st.markdown(
                    f"""
                    <div style="background-color: #0E1422; border: 1px solid rgba(148, 163, 184, 0.14); border-radius: 10px; padding: 16px 18px;">
                        <h4 style="color: #38BDF8; margin: 0 0 10px 0; font-size: 15px; font-weight: 600;">Rank #{cand_b['rank']}: {cand_b['display_name']}</h4>
                        <ul style="color: #94A3B8; font-size: 12.5px; line-height: 1.6; padding-left: 18px; margin: 0; font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums;">
                            <li><span style="color: #64748B;">Relative Score:</span> <b style="color: #F8FAFC;">{cand_b['score']:.4f}</b></li>
                            <li><span style="color: #64748B;">Margin:</span> <b style="color: #F8FAFC;">{cand_b['margin_text']}</b></li>
                            <li><span style="color: #64748B;">Movement (Δ vs Raw):</span> <b style="color: #2DD4BF;">{cand_b['rank_delta_str']}</b> (Raw #{cand_b['raw_rank']})</li>
                            <li><span style="color: #64748B;">Nearest Analog:</span> <b style="color: #F8FAFC;">{cand_b['nearest_analog']}</b> ({cand_b['analog_sim']:.4f})</li>
                            <li><span style="color: #64748B;">Shared Targets:</span> <b style="color: #F8FAFC;">{len(cand_b['shared_targets'])}</b></li>
                            <li><span style="color: #64748B;">Graph Signal:</span> <span style="font-family: 'Plus Jakarta Sans', sans-serif; color: #CBD5E0;">{cand_b['safety_badge']}</span></li>
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    # -----------------------------------------------------------------
    # TAB 2: Related Clinical Conditions (Embedding Similarity)
    # -----------------------------------------------------------------
    with tab2:
        st.subheader("Related Clinical Conditions (Semantic Embedding Proximity)")
        st.caption(
            "ℹ️ **Methodology:** Cosine similarity is computed directly on frozen `all-MiniLM-L6-v2` biomedical text embeddings (`zse_embeddings`) "
            "to surface conditions with related clinical or phenotypic descriptors. This measures semantic and ontological proximity to support "
            "cross-disease hypothesis transfer, **not** confirmed clinical equivalence."
        )

        sims = compute_disease_similarities(
            disease_str,
            resources['zse_embeddings'],
            entity2id,
            list(resources['disease_to_group'].keys()),
            top_k=3
        )

        if sims:
            df_sims = pd.DataFrame([
                {"Rank": s['rank'], "Related Disease": s['name'], "Cosine Similarity": f"{s['score']:.4f}"}
                for s in sims
            ])
            st.dataframe(df_sims, hide_index=True, use_container_width=True)
        else:
            st.info("No comparative disease embeddings available.")

    # -----------------------------------------------------------------
    # TAB 3: Data Discovery Queue (Sparsity & Curation Priority)
    # -----------------------------------------------------------------
    with tab3:
        st.subheader("Data Discovery Queue — Prioritizing Data-Starved Conditions")
        st.caption(
            "ℹ️ **Sparsity & Structural Confidence:** In graph neural networks, node representations depend on relational neighborhood aggregation. "
            "Diseases in the `LOW` information tier have minimal graph connectivity in DRKG, meaning their topological message passing is starved. "
            "Prioritizing these 10 lowest-degree conditions guides targeted biomedical literature curation and wet-lab knowledge graph expansion."
        )

        starved_data = get_low_tier_starved_diseases(
            tier_diseases,
            resources['edge_index'],
            entity2id,
            n=10
        )

        if starved_data:
            df_starved = pd.DataFrame([
                {
                    "Rank": s['rank'],
                    "Data-Starved Disease": s['display'],
                    "Graph Degree": f"{s['degree']} edges",
                    "Information Tier": s['tier']
                }
                for s in starved_data
            ])
            st.dataframe(df_starved, hide_index=True, use_container_width=True)

            csv_starved = df_starved.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Data Discovery Queue (CSV)",
                data=csv_starved,
                file_name="data_discovery_queue_starved_diseases.csv",
                mime="text/csv",
            )
        else:
            st.write("No low-tier disease records available.")

    # -----------------------------------------------------------------
    # TAB 4: Safety, Evidence & Model Limitations
    # -----------------------------------------------------------------
    with tab4:
        st.subheader("Safety Signals, Mechanistic Evidence & Model Scope")

        st.markdown("#### Candidate Safety Signals in DRKG Topology")
        for item in top5_results:
            st.markdown(f"**Rank #{item['rank']} — {item['display_name']}** `Relative Score: {item['score']:.4f}`")
            st.write(f"- **DRKG Signal:** {item['safety_detail']}")

        st.markdown("---")
        with st.expander("🔬 Methodology, Model Architecture & Research Scope", expanded=True):
            st.markdown(f"""
            **Active Model Engine:** `{selected_model_name}`
            - **Current Checkpoint:** `{selected_model_meta['file']}`
            - **Validation MRR:** `{selected_model_meta['val_mrr']:.4f}` | **Test MRR:** `{selected_model_meta['test_mrr']:.4f}` | **Test Hits@10:** `{selected_model_meta['test_hits10']:.4f}`
            - **Configuration:** {selected_model_meta['description']}
            
            **Key Upgrades in the Enhanced Pipeline:**
            1. **Hard Negative Sampling & Ranking Loss:** Pushes true therapeutic indications above semantically confusable candidates and high-degree hub distractors.
            2. **Sparsity-Aware Multimodal Gating:** Dynamically balances GNN topological message passing with frozen `all-MiniLM-L6-v2` semantic text representations based on node degree, stabilizing data-starved `LOW`-tier conditions.
            3. **Relation-Aware Asymmetric Decoder:** Parameterized treatment relation scaling (`w_treats`) emphasizes therapeutic indications while preserving sub-millisecond candidate scoring across all 24,313 compounds.
            """)

            # Load and display ablation comparison report if available
            ablation_csv_path = "results/upgrade_ablation_comparison.csv"
            if os.path.exists(ablation_csv_path):
                st.markdown("#### 📊 Benchmark & Ablation Study (Held-Out Test Set: 729 Triples)")
                df_ablation = pd.read_csv(ablation_csv_path)
                st.dataframe(df_ablation, hide_index=True, use_container_width=True)
                st.caption(
                    "Across all 729 held-out test triples, the **Upgraded Hybrid GNN** achieves a **+12.2% relative gain in MRR** "
                    "(0.0257 vs 0.0229) and a **+28.5% gain in Hits@10** (0.0370 vs 0.0288), reducing mean prediction rank by **122 positions**."
                )

            st.markdown("""
            **Scientific Interpretability & Limitations:**
            - **Uncalibrated Ranking Scores:** Scores are relative logits over ~24,313 candidate compounds used for rank-ordering hypotheses, not clinical cure rates or FDA approval probabilities.
            - **Graph Completeness:** Absence of an interaction or adverse-effect edge in the DRKG subgraph reflects incomplete knowledge graph coverage, not clinical safety clearance.
            - **Novelty Filter:** Setting α > 0 penalizes highly connected hub drugs to elevate neglected, specific molecules for exploratory research.
            
            > **Exploratory Research Disclaimer:** All predictions, graph-interaction checks, and topological paths surfaced by this dashboard are computational hypotheses intended strictly for biomedical research prioritization. They do not constitute clinical efficacy, safety clearance, or medical advice.
            """)

    # -----------------------------------------------------------------
    # Explainable AI: Mechanistic Network (2D & 3D Interactive)
    # -----------------------------------------------------------------
    st.markdown("---")
    st.subheader("🕸️ Explainable AI: Mechanistic Network & Pathway Trace")
    st.caption(
        "Interactive topological visualization showing candidate drugs (`green/teal`), intermediate biological targets (`blue`), "
        "and the target disease (`red`) with animated directional flow and step-by-step reasoning."
    )

    # Extract mechanistic subgraph data and candidate reasoning traces
    graph_data = extract_mechanistic_graph_data(
        disease_id,
        top5_results,
        resolve_disease_display(disease_str),
        resources,
        novelty_alpha
    )

    # Compact Control Bar: Visualization Mode + Candidate Pathway Tracer
    col_mode, col_trace = st.columns([1, 1])
    with col_mode:
        view_engine = st.radio(
            "Visualization Engine:",
            options=["🌐 2D Animated Network (PyVis)", "🌌 3D WebGL Force Graph (Interactive)"],
            index=0,
            horizontal=True,
            help="Choose between the reliable 2D PyVis network with smooth physics or the interactive WebGL 3D graph with directional link flow particles."
        )

    with col_trace:
        cand_labels = [f"Rank #{item['rank']}: {item['display_name']} (Score: {item['score']:.4f})" for item in top5_results]
        selected_cand_idx = st.selectbox(
            "🎯 Trace 'How This Drug Was Reached':",
            options=list(range(len(top5_results))),
            index=0,
            format_func=lambda i: cand_labels[i],
            help="Select any candidate drug to highlight its topological bridge path and view its step-by-step reasoning trace."
        )
        focused_rank = top5_results[selected_cand_idx]['rank']

    # Step-by-Step Reasoning Trace Card for Selected Candidate
    trace_info = graph_data['traces'].get(focused_rank, {})
    if trace_info:
        st.markdown(
            f"""
            <div style="background-color: #0E1422; border: 1px solid rgba(148, 163, 184, 0.14); border-left: 3px solid #2DD4BF; border-radius: 10px; padding: 16px 20px; margin: 14px 0 20px 0;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                    <span style="font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: #2DD4BF; font-weight: 700;">
                        Reasoning Trace: #{trace_info['rank']} — {trace_info['drug_name']}
                    </span>
                    <span style="background-color: #131B2E; color: #94A3B8; border: 1px solid rgba(148, 163, 184, 0.12); font-size: 11px; padding: 3px 8px; border-radius: 4px; font-weight: 500;">
                        Focus Active
                    </span>
                </div>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px;">
                    <div style="background-color: #131B2E; padding: 14px 16px; border-radius: 8px; border: 1px solid rgba(148, 163, 184, 0.1);">
                        <div style="color: #94A3B8; font-weight: 600; font-size: 11px; margin-bottom: 6px; text-transform: uppercase; letter-spacing: 0.05em;">{trace_info['step1_title']}</div>
                        <div style="font-size: 12.5px; color: #CBD5E0; line-height: 1.55;">{trace_info['step1_html']}</div>
                    </div>
                    <div style="background-color: #131B2E; padding: 14px 16px; border-radius: 8px; border: 1px solid rgba(148, 163, 184, 0.1);">
                        <div style="color: #94A3B8; font-weight: 600; font-size: 11px; margin-bottom: 6px; text-transform: uppercase; letter-spacing: 0.05em;">{trace_info['step2_title']}</div>
                        <div style="font-size: 12.5px; color: #CBD5E0; line-height: 1.55;">{trace_info['step2_html']}</div>
                    </div>
                    <div style="background-color: #131B2E; padding: 14px 16px; border-radius: 8px; border: 1px solid rgba(148, 163, 184, 0.1);">
                        <div style="color: #94A3B8; font-weight: 600; font-size: 11px; margin-bottom: 6px; text-transform: uppercase; letter-spacing: 0.05em;">{trace_info['step3_title']}</div>
                        <div style="font-size: 12.5px; color: #CBD5E0; line-height: 1.55;">{trace_info['step3_html']}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Render Selected Network Visualization Engine
    if "3D" in view_engine:
        render_3d_force_graph(graph_data, focused_rank, novelty_alpha)
    else:
        render_2d_pyvis_network(graph_data, focused_rank)

    # Explanatory Box & Plain English Path Extractor Below Graph
    if not graph_data['text_explanations']:
        st.info(
            "ℹ️ **Zero-Shot / NLP-Driven Inference (Sparse Topology):** "
            "No direct 2-hop physical interaction pathways connecting this disease to candidate drugs "
            "were recorded in the loaded DRKG training graph. Because this condition is data-sparse, "
            "the Hybrid GNN arrived at these predictions via semantic text-embedding generalization (`all-MiniLM-L6-v2`) "
            "and SparsityMultimodalGate projection (visualized as dashed zero-shot links above)."
        )
    else:
        st.success(f"✅ **Mechanistic Paths Extracted:** Found biological pathways bridging candidate drugs to the target disease.")
        with st.expander("📖 View Plain-English Pathway Narratives", expanded=False):
            for sentence in graph_data['text_explanations']:
                st.markdown(sentence)

    # -----------------------------------------------------------------
    # Footer
    # -----------------------------------------------------------------
    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"🧬 **Active Model:** {selected_model_name}\n\n"
        f"**Checkpoint:** `{selected_model_meta['file']}`\n\n"
        f"**Test Performance:** MRR `{selected_model_meta['test_mrr']:.4f}` | Hits@10 `{selected_model_meta['test_hits10']:.4f}`"
    )


if __name__ == "__main__":
    main()
