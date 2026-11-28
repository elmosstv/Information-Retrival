class RetrievalModel:
    name = "base"

    def search(self, query: str, k: int = 100) -> dict:
        """Return {doc_id: score} for the top-k documents."""
        raise NotImplementedError