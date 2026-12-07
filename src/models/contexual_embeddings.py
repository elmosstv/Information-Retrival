import numpy as np
from elasticsearch import helpers
from sentence_transformers import SentenceTransformer

from src.es_client import get_client
from src.models.base import RetrievalModel

MODEL_NAME = "sentence-transformers/msmarco-MiniLM-L6-v3"
EMB_INDEX = "scifact_embeddings"


class DenseRetrieval(RetrievalModel):
    name = "dense_minilm"

    def __init__(self):
        self.model = SentenceTransformer(MODEL_NAME)

        # Load all stored document vectors from Elasticsearch ONCE.
        es = get_client()
        self.doc_ids, vectors = [], []
        for hit in helpers.scan(
            es,
            index=EMB_INDEX,
            query={"query": {"match_all": {}}, "_source": {"exclude_vectors": False}},
        ):
            self.doc_ids.append(hit["_id"])
            vectors.append(hit["_source"]["embedding"])

        # Turn the list of vectors into one matrix: shape (5183, 384)
        self.doc_matrix = np.array(vectors, dtype=np.float32)   

    def search(self, query, k=100):
        # Encode the query the SAME way as the documents (raw text, normalized)
        q = self.model.encode(query, normalize_embeddings=True)

        # Cosine similarity with every document at once (vectors have length 1)
        scores = self.doc_matrix @ q

        top = np.argsort(-scores)[:k]
        return {self.doc_ids[i]: float(scores[i]) for i in top}


if __name__ == "__main__":
    model = DenseRetrieval()
    results = model.search("Vitamin D deficiency increases the risk of diabetes.", k=5)
    for doc_id, score in results.items():
        print(doc_id, round(score, 3))