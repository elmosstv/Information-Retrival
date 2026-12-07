from src.client import get_client
from src.models.base import RetrievalModel

class ElasticVSM(RetrievalModel):
    name = "elasticsearch_vsm"

    def __init__(self):
        self.es = get_client()

    def search(self, query, k=100):
        resp = self.es.search(
            index="scifact_docs",
            size=k,
            query={"multi_match": {"query": query, "fields": ["title", "text"]}},
        )
        return {hit["_id"]: hit["_score"] for hit in resp["hits"]["hits"]}