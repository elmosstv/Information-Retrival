import numpy as np
import networkx.algorithms.link_analysis.pagerank_alg as _pagerank_alg
if not hasattr(_pagerank_alg, "pagerank_numpy"):
    _pagerank_alg.pagerank_numpy = _pagerank_alg.pagerank

from gowpy.feature_extraction.gow import TwidfVectorizer
from src.data.loaders import load_documents
from src.models.base import RetrievalModel
from src.preprocessing import preprocess


class GraphOfWords(RetrievalModel):
    name = "graph_of_words"

    def __init__(self, window_size=4, directed=False, b=0.003):
        docs = load_documents()
        self.doc_ids = list(docs.keys())

        self.vectorizer = TwidfVectorizer(
            tokenizer=preprocess,      
            window_size=window_size,   
            directed=directed,
            b=b,                       
            norm=None,                 
        )
        # One row per document, one column per term, value = TW-IDF weightÍ
        self.doc_matrix = self.vectorizer.fit_transform(
            [docs[d] for d in self.doc_ids]
        ).tocsc()
        self.vocabulary = self.vectorizer.tw_vectorizer_.vocabulary_   # term -> column

    def search(self, query, k=100):
        # Columns of the query terms that exist in the vocabulary
        cols = [self.vocabulary[t] for t in set(preprocess(query)) if t in self.vocabulary]
        if not cols:
            return {}

        # TW-IDF score = sum of the document's weights for the query terms
        scores = np.asarray(self.doc_matrix[:, cols].sum(axis=1)).ravel()

        top = np.argsort(-scores)[:k]
        return {self.doc_ids[i]: float(scores[i]) for i in top if scores[i] > 0}


if __name__ == "__main__":
    model = GraphOfWords()
    results = model.search("Vitamin D deficiency increases the risk of diabetes.", k=5)
    for doc_id, score in results.items():
        print(doc_id, round(score, 3))