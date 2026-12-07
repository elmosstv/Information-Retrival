from elasticsearch import helpers
from sentence_transformers import SentenceTransformer

from src.data.loaders import load_documents
from src.es_client import get_client

MODEL_NAME = "sentence-transformers/msmarco-MiniLM-L6-v3"
EMB_INDEX = "scifact_embeddings"
DIMS = 384

es = get_client()

# 1. Read documents from Elasticsearch (raw "title text", no preprocessing)
docs = load_documents()
doc_ids = list(docs.keys())
texts = [docs[d] for d in doc_ids]

# 2. Encode every document into a 384-number vector
model = SentenceTransformer(MODEL_NAME)
embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True,   # length 1, so dot product = cosine similarity
)

# 3. Create the index with a dense_vector field
if es.indices.exists(index=EMB_INDEX):
    es.indices.delete(index=EMB_INDEX)
es.indices.create(index=EMB_INDEX, mappings={
    "properties": {
        "embedding": {
            "type": "dense_vector",
            "dims": DIMS,
            "index": True,           # enables Elasticsearch kNN search (useful for RAG)
            "similarity": "cosine",
        }
    }
})

# 4. Store one vector per document, with the same _id as in scifact_docs
helpers.bulk(es, (
    {"_index": EMB_INDEX, "_id": doc_id, "_source": {"embedding": emb.tolist()}}
    for doc_id, emb in zip(doc_ids, embeddings)
))
es.indices.refresh(index=EMB_INDEX)
print("Embeddings in ES:", es.count(index=EMB_INDEX)["count"], "| shape:", embeddings.shape)