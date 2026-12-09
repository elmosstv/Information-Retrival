from beir.retrieval.evaluation import EvaluateRetrieval

K_VALUES = [10, 100]


def evaluate(qrels, results):
    """
    qrels:   {query_id: {doc_id: relevance}}
    results: {query_id: {doc_id: score}}
    Returns one dict, e.g. {"NDCG@10": 0.67, "Recall@100": 0.92, "MRR@10": 0.63, ...}
    """
    ndcg, _map, recall, precision = EvaluateRetrieval.evaluate(
        qrels, results, K_VALUES, ignore_identical_ids=False
    )
    mrr = EvaluateRetrieval.evaluate_custom(qrels, results, K_VALUES, metric="mrr")
    return {**ndcg, **_map, **recall, **precision, **mrr}