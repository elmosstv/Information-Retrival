from collections import defaultdict                      # 
from elasticsearch import NotFoundError, helpers         
from src.es_client import get_client
from src.models.base import RetrievalModel
from src.preprocessing import preprocess


class OkapiBM25(RetrievalModel):
    name = "okapi_bm25"

    def __init__(self, k1=1.5, b=0.75):
        # Use the same k1 and b for rank_bm25 so the comparison is fair
        self.k1 = k1
        self.b = b
        self.es = get_client()
        
        coll_stats = self.es.get(index="scifact_collection_stats", id="scifact")["_source"]
        self.avg_doc_len = coll_stats["avg_doc_len"]
        self.doc_len = {
            hit["_id"]: hit["_source"]["length"]
            for hit in helpers.scan(self.es, index="scifact_doc_stats",
                                    query={"query": {"match_all": {}}})
        }

    def search(self, query, k=100):
        tokens = preprocess(query)
        scores = defaultdict(float)

        for term in tokens:
            try:
                term_data = self.es.get(index="scifact_inverted_index", id=term)["_source"]
            except NotFoundError:
                continue

            idf = term_data["idf_bm25"]
            postings = term_data["postings"]

            for posting in postings:
                doc_id = posting["doc_id"]
                term_freq = posting["term_freq"]
                doc_len = self.doc_len[doc_id]            

                score = idf * (term_freq * (self.k1 + 1)) / (
                    term_freq + self.k1 * (1 - self.b + self.b * (doc_len / self.avg_doc_len))
                )
                scores[doc_id] += score

        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_scores[:k])


if __name__ == "__main__":
    model = OkapiBM25()
    results = model.search("Vitamin D deficiency increases the risk of diabetes.", k=5)
    for doc_id, score in results.items():
        print(doc_id, round(score, 3))