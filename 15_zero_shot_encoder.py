"""
15_zero_shot_encoder.py — Zero-Shot Text Embeddings for the Hybrid GNN.

Encodes every DRKG entity (97,238 entities, integer IDs 0..97237 as built by
01_data_prep.py) into a 384-dim text embedding using the sentence-transformers
model all-MiniLM-L6-v2, so a downstream hybrid GNN can use language-level
features as node input features (zero-shot: no training on DRKG triples).

Alignment guarantee: embeddings[i] encodes the entity string id2entity[i] from
the stage-01 checkpoint — i.e. the row order is exactly the global entity ID
order 0..97237 (NOT the 68,457-node GNN subgraph space).

Name cleaning: DRKG ships entity IDs, not names (raw/entity2src.tsv is
provenance only). Each ID "TYPE::REST" is turned into a readable phrase, e.g.
    Compound::DB01050      -> "drug compound DB01050"
    Disease::MESH:D000544  -> "disease MESH D000544"
    Gene::1956             -> "gene 1956"
    Side Effect::C0013227  -> "side effect C0013227"

Memory-efficient: batched encoding (batch_size=256, chunked at 8,192) on CPU;
final tensor is 97,238 x 384 float32 (~150 MB).

Output: checkpoints/zero_shot_embeddings.pt
    {"embeddings": FloatTensor [97238, 384],
     "model_name", "dim", "n_entities", "sample_texts"}

Run AFTER: 01_data_prep.py (needs the entity dictionary).
"""

import sys

import torch

from kg_common import CKPT_DIR, section, require_checkpoints

BATCH_SIZE = 256
CHUNK_SIZE = 8_192
MODEL_NAME = "all-MiniLM-L6-v2"

# readable type word for every DRKG entity prefix (from the stage-01 census)
TYPE_WORDS = {
    "Compound": "drug compound",
    "Disease": "disease",
    "Gene": "gene",
    "Biological Process": "biological process",
    "Molecular Function": "molecular function",
    "Cellular Component": "cellular component",
    "Pathway": "pathway",
    "Side Effect": "side effect",
    "Symptom": "symptom",
    "Anatomy": "anatomy",
    "Atc": "ATC drug class",
    "Pharmacologic Class": "pharmacologic class",
    "Tax": "taxonomy",
}


def load_entity_dictionary():
    """Return (id2entity, n_entities) covering ALL 97,238 DRKG entities in
    integer-ID order. Prefers the stage-01 checkpoint; falls back to
    entity_relation_maps.pt (entity2id only -> inverted)."""
    splits = CKPT_DIR / "splits_and_mappings.pt"
    maps = CKPT_DIR / "entity_relation_maps.pt"
    require_checkpoints([maps if not splits.exists() else splits])
    if splits.exists():
        ckpt = torch.load(splits, weights_only=False)
        id2entity = {int(k): v for k, v in ckpt["id2entity"].items()}
    else:
        ckpt = torch.load(maps, weights_only=False)
        id2entity = {v: k for k, v in ckpt["entity2id"].items()}
    n = len(id2entity)
    missing = [i for i in range(n) if i not in id2entity]
    if missing:
        raise RuntimeError(f"Non-contiguous entity IDs: missing {len(missing)}")
    return id2entity, n


def clean_entity_name(raw):
    """"Compound::DB01050" -> "drug compound DB01050" etc."""
    if "::" in raw:
        prefix, rest = raw.split("::", 1)
    else:
        prefix, rest = "Entity", raw
    type_word = TYPE_WORDS.get(prefix, prefix.lower())
    rest = rest.replace("::", " ").replace(":", " ").replace("_", " ").strip()
    return f"{type_word} {rest}".strip()


def main():
    section("15: ZERO-SHOT TEXT ENCODER — SETUP")
    id2entity, n_entities = load_entity_dictionary()
    print(f"Entity dictionary: {n_entities:,} entities (IDs 0..{n_entities - 1:,})")
    prefix_census = {}
    for i in range(n_entities):
        p = id2entity[i].split("::")[0]
        prefix_census[p] = prefix_census.get(p, 0) + 1
    print("Entity type census:", dict(sorted(prefix_census.items(),
                                            key=lambda kv: -kv[1])))

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("sentence-transformers is not installed.\n"
                 "-> Run: pip install sentence-transformers\n"
                 "   then re-run this script.")

    section("15: CLEAN ENTITY NAMES")
    texts = [clean_entity_name(id2entity[i]) for i in range(n_entities)]
    print("Sample cleaned names:")
    for i in [0, 1, 2, 3, 4]:
        print(f"  id {i}: {id2entity[i]!r} -> {texts[i]!r}")

    section("15: ENCODE WITH all-MiniLM-L6-v2 (CPU, batched)")
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    print(f"Model loaded: {MODEL_NAME} | output dim "
          f"{model.get_sentence_embedding_dimension()}")
    embeddings = torch.empty(n_entities,
                             model.get_sentence_embedding_dimension(),
                             dtype=torch.float32)
    n_chunks = (n_entities + CHUNK_SIZE - 1) // CHUNK_SIZE
    for c in range(n_chunks):
        lo, hi = c * CHUNK_SIZE, min((c + 1) * CHUNK_SIZE, n_entities)
        emb = model.encode(texts[lo:hi], batch_size=BATCH_SIZE,
                           show_progress_bar=False, convert_to_numpy=True)
        embeddings[lo:hi] = torch.from_numpy(emb).float()
        done = min(hi, n_entities)
        print(f"  ... encoded {done:,}/{n_entities:,} entities "
              f"(chunk {c + 1}/{n_chunks})")

    section("15: SANITY CHECKS AND SAVE")
    assert embeddings.shape[0] == n_entities
    assert not torch.isnan(embeddings).any(), "NaNs in embeddings"
    norms = embeddings.norm(dim=1)
    print(f"Embedding tensor : {tuple(embeddings.shape)} "
          f"({embeddings.numel() * 4 / 1e6:.0f} MB, float32)")
    print(f"Norm stats       : min={norms.min():.3f} mean={norms.mean():.3f} "
          f"max={norms.max():.3f} (MiniLM outputs are ~unit-normalized)")
    out = CKPT_DIR / "zero_shot_embeddings.pt"
    torch.save({
        "embeddings": embeddings,
        "model_name": MODEL_NAME,
        "dim": embeddings.shape[1],
        "n_entities": n_entities,
        "alignment": "embeddings[i] encodes id2entity[i] "
                     "(global DRKG entity IDs 0..97237 from stage 01)",
        "sample_texts": texts[:5],
    }, out)
    print(f"Saved: {out}")
    print("STAGE 15 COMPLETE.")


if __name__ == "__main__":
    main()
