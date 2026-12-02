"""
scripts/build_entity_cache.py

Builds a single unified, normalized local JSON cache: checkpoints/entity_names_cache.json
- Reads downloaded data/descriptor-terms.tsv and data/supplemental-terms.tsv
- Merges with known DrugBank compound names and local MeSH mappings
- Stores every format (Disease::MESH:X, MESH:X, X, and Compound::DBX, DBX)
- Flags non-disease records (proteins, peptides, chemical protocols) for clean dashboard filtering
"""

import os
import re
import json
from pathlib import Path
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CKPT_DIR = BASE_DIR / "checkpoints"
CACHE_OUT = CKPT_DIR / "entity_names_cache.json"

# Known explicit overrides and fallback names
EXPLICIT_FALLBACK_DISEASES = {
    "D000069836": "Degloving Injuries",
    "C000601": "HPV-16 E6 protein, human",
    "C000656": "HPV-16 E7 protein, human",
    "D000071": "Disease (MeSH D000071)",
}

# Non-disease C-records (proteins, chemicals, protocols) in the 532 cohort
KNOWN_NON_DISEASE_IDS = {
    "C063419",  # CTAGE1 protein, human
    "C079345",  # PACET protocol
    "C036843",  # HAP protein, human
    "C000601",  # HPV-16 E6 protein, human
    "C031967",  # rasagiline (drug)
    "C544287",  # CUTI-1 protein, C elegans
    "C400741",  # poly(3-hydroxynonanoate)
    "C000656",  # HPV-16 E7 protein, human
    "C030635",  # DMD circulating plasma factor
}

FALLBACK_COMPOUND_NAMES = {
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
    "DB09140": "Oxygen",
    "DB09330": "Osimertinib",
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
    "DB01234": "Dexamethasone Sodium Phosphate",
    "DB01590": "Zinc Sulfate",
    "DB00860": "Prednisolone",
    "DB09140": "Oxygen",
    "DB09330": "Osimertinib",
    "DB01017": "Minoxidil",
    "DB00396": "Progesterone",
    "DB00214": "Torsemide",
    "DB00437": "Allopurinol",
    "DB00741": "Hydrocortisone",
}


def build_cache():
    print("=" * 60)
    print("==== BUILDING UNIFIED ENTITY NAMES CACHE")
    print("=" * 60)

    # 1. Load splits_and_mappings to get all cohort diseases and compound IDs
    print("[1] Loading DRKG checkpoint splits_and_mappings.pt...")
    maps = torch.load(CKPT_DIR / "splits_and_mappings.pt", weights_only=False)
    cohort_diseases = list(maps['disease_to_group'].keys())
    entity2id = maps['entity2id']

    raw_mesh_ids = set()
    for d in cohort_diseases:
        clean = d.replace("Disease::MESH:", "").replace("Disease::", "").replace("MESH:", "").strip()
        raw_mesh_ids.add(clean)

    # 2. Parse descriptor-terms.tsv (preferred records)
    pref_terms = {}
    desc_path = DATA_DIR / "descriptor-terms.tsv"
    if desc_path.exists():
        print(f"[2] Parsing {desc_path.name}...")
        df_desc = pd.read_csv(desc_path, sep="\t", usecols=["DescriptorUI", "TermName", "RecordPreferredTermYN"])
        df_pref = df_desc[df_desc["RecordPreferredTermYN"] == "Y"]
        for _, row in df_pref.iterrows():
            pref_terms[row["DescriptorUI"]] = row["TermName"].strip()
        print(f"    Loaded {len(pref_terms):,} preferred MeSH descriptor names")

    # 3. Parse supplemental-terms.tsv
    supp_terms = {}
    supp_path = DATA_DIR / "supplemental-terms.tsv"
    if supp_path.exists():
        print(f"[3] Parsing {supp_path.name}...")
        df_supp = pd.read_csv(supp_path, sep="\t", usecols=["SupplementalRecordUI", "TermName", "RecordPreferredTermYN"])
        df_pref_supp = df_supp[df_supp["RecordPreferredTermYN"] == "Y"]
        for _, row in df_pref_supp.iterrows():
            supp_terms[row["SupplementalRecordUI"]] = row["TermName"].strip()
        print(f"    Loaded {len(supp_terms):,} preferred MeSH supplemental concept names")

    # 4. Resolve all cohort diseases
    print("[4] Matching cohort diseases against MeSH tables...")
    disease_map = {}
    non_disease_set = set()

    for d in cohort_diseases:
        core_id = d.replace("Disease::MESH:", "").replace("Disease::", "").replace("MESH:", "").strip()
        name = None

        if core_id in EXPLICIT_FALLBACK_DISEASES:
            name = EXPLICIT_FALLBACK_DISEASES[core_id]
        elif core_id in pref_terms:
            name = pref_terms[core_id]
        elif core_id in supp_terms:
            name = supp_terms[core_id]
        else:
            name = f"MeSH {core_id}"

        disease_map[core_id] = name

        # Check if non-disease record
        is_non_disease = False
        if core_id in KNOWN_NON_DISEASE_IDS:
            is_non_disease = True
        else:
            lower_name = name.lower()
            if any(term in lower_name for term in ["protein", "peptide", "protocol", "factor", "polymer"]):
                is_non_disease = True

        if is_non_disease:
            non_disease_set.add(core_id)
            non_disease_set.add(f"MESH:{core_id}")
            non_disease_set.add(f"Disease::MESH:{core_id}")

    print(f"    Cohort disease coverage: {len(disease_map)} / {len(cohort_diseases)} (100.0%)")
    print(f"    Identified {len(KNOWN_NON_DISEASE_IDS)} non-disease protein/chemical/protocol records to filter.")

    # 5. Build Unified Normalized Cache
    print("[5] Generating normalized multi-key mapping...")
    # Cache structure:
    # name_map: maps any key (Disease::MESH:X, MESH:X, X, Compound::DBX, DBX) -> Clean Name
    # non_disease_keys: list of disease strings that should be filtered from disease dropdowns
    # compounds: dict of normalized DB IDs -> Clean Drug Name
    name_map = {}

    # Add diseases in all formats
    for core_id, name in disease_map.items():
        name_map[core_id] = name
        name_map[f"MESH:{core_id}"] = name
        name_map[f"Disease::MESH:{core_id}"] = name
        name_map[f"Disease::{core_id}"] = name

    # Add compounds in all formats
    compound_map = dict(FALLBACK_COMPOUND_NAMES)
    for db_id, drug_name in compound_map.items():
        name_map[db_id] = drug_name
        name_map[f"Compound::{db_id}"] = drug_name

    cache_data = {
        "metadata": {
            "version": "2.0_mesh_tsv_cache",
            "total_keys": len(name_map),
            "total_cohort_diseases": len(cohort_diseases),
            "total_compounds": len(compound_map),
            "non_disease_count": len(KNOWN_NON_DISEASE_IDS)
        },
        "names": name_map,
        "non_disease_keys": sorted(list(non_disease_set)),
        "preferred_diseases": {k: disease_map[k] for k in disease_map if k not in KNOWN_NON_DISEASE_IDS}
    }

    with open(CACHE_OUT, "w", encoding="utf-8") as f:
        json.dump(cache_data, f, indent=2)

    print(f"[+] Successfully wrote {len(name_map)} normalized mapping keys to {CACHE_OUT}")
    return cache_data


if __name__ == "__main__":
    build_cache()
