import math
from collections import Counter, defaultdict

from elasticsearch import NotFoundError, helpers

from src.es_client import get_client
from src.models.base import RetrievalModel
from src.preprocessing import preprocess


class VSM(RetrievalModel):
    name = "vsm"

    def __init__(self):
        # No k1, b or avg_doc_len: VSM has no parameters
        self.es = get_client()

        # Load every document's norm ONCE (computed in build_index as raw tf * idf_vsm)
        self.doc_norm = {
            hit["_id"]: hit["_source"]["vsm_norm"]
            for hit in helpers.scan(self.es, index="scifact_doc_stats",
                                    query={"query": {"match_all": {}}})
        }

    def search(self, query, k=100):
        # Count query terms: a term appearing twice gets double weight
        query_tf = Counter(preprocess(query))

        dot = defaultdict(float)     # doc_id -> dot product with the query
        query_norm_sq = 0.0          # running sum of w_q^2

        for term, q_tf in query_tf.items():
            try:
                term_data = self.es.get(index="scifact_inverted_index", id=term)["_source"]
            except NotFoundError:
                continue             # unknown term: no idf, so it's left out entirely

            idf = term_data["idf_vsm"]
            w_q = q_tf * idf                         # query weight: raw tf * idf
            query_norm_sq += w_q ** 2

            for posting in term_data["postings"]:
                w_d = posting["term_freq"] * idf     # document weight: SAME formula as build_index
                dot[posting["doc_id"]] += w_q * w_d

        query_norm = math.sqrt(query_norm_sq)
        if query_norm == 0:
            return {}                # no query term exists in the collection

        # Cosine similarity = dot / (|q| * |d|)
        scores = {
            doc_id: d / (query_norm * self.doc_norm[doc_id])
            for doc_id, d in dot.items()
            if self.doc_norm[doc_id] > 0
        }

        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_scores[:k])


if __name__ == "__main__":
    model = VSM()
    results = model.search("Vitamin D deficiency increases the risk of diabetes.", k=5)
    for doc_id, score in results.items():
        print(doc_id, round(score, 3))