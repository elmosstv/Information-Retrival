import numpy as np
from rank_bm25 import BM25Okapi

from src.data.loaders import load_documents
from src.models.base import RetrievalModel
from src.preprocessing import preprocess


class LibraryBM25(RetrievalModel):
    name = "rank_bm25"

    def __init__(self, k1=1.5, b=0.75):
        # Documents from Elasticsearch, tokenized with the SAME preprocessing as your BM25
        docs = load_documents()
        self.doc_ids = list(docs.keys())
        tokenized = [preprocess(docs[d]) for d in self.doc_ids]

        # Same k1 and b as your OkapiBM25, so only the implementation differs
        self.bm25 = BM25Okapi(tokenized, k1=k1, b=b)

    def search(self, query, k=100):
        # One score for EVERY document (5183 numbers)
        scores = self.bm25.get_scores(preprocess(query))

        # Positions of the k highest scores
        top = np.argsort(-scores)[:k]

        # rank_bm25 also scores documents with no query term (score 0), so drop those
        return {self.doc_ids[i]: float(scores[i]) for i in top if scores[i] > 0}


if __name__ == "__main__":
    model = LibraryBM25()
    results = model.search("Vitamin D deficiency increases the risk of diabetes.", k=5)
    for doc_id, score in results.items():
        print(doc_id, round(score, 3))