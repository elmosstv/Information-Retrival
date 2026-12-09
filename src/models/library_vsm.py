import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.data.loaders import load_documents
from src.models.base import RetrievalModel
from src.preprocessing import preprocess


class LibraryVSM(RetrievalModel):
    name = "sklearn_tfidf"

    def __init__(self):
        docs = load_documents()
        self.doc_ids = list(docs.keys())

        self.vectorizer = TfidfVectorizer(
            tokenizer=preprocess,   # same preprocessing as your VSM
            lowercase=False,        # preprocess already lowercases
            token_pattern=None,     # silences a warning, since we give our own tokenizer
        )
        # One row per document, L2-normalized TF-IDF vectors
        self.doc_matrix = self.vectorizer.fit_transform([docs[d] for d in self.doc_ids])

    def search(self, query, k=100):
        q = self.vectorizer.transform([query])
        # Vectors are L2-normalized, so the dot product IS the cosine similarity
        scores = linear_kernel(q, self.doc_matrix).ravel()
        top = np.argsort(-scores)[:k]
        return {self.doc_ids[i]: float(scores[i]) for i in top if scores[i] > 0}


if __name__ == "__main__":
    model = LibraryVSM()
    results = model.search("Vitamin D deficiency increases the risk of diabetes.", k=5)
    for doc_id, score in results.items():
        print(doc_id, round(score, 3))