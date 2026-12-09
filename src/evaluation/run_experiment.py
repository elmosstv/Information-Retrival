import csv
import json
import os
import time

from src.data.loaders import load_qrels, load_queries
from src.evaluation.metrics import evaluate
from src.models.bm25 import OkapiBM25
from src.models.vsm import VSM
from src.models.library_vsm import LibraryVSM
from src.models.graph_of_words import GraphOfWords
from src.models.contexual_embeddings import DenseRetrieval
from src.models.es_bm25 import ElasticBM25 
from src.models.library_bm25 import LibraryBM25  

# Classes, not objects: each model is created inside the loop so we can time it
MODEL_CLASSES = [OkapiBM25, VSM, GraphOfWords, DenseRetrieval, ElasticBM25, LibraryVSM, LibraryBM25]

REPORT_METRICS = ["NDCG@10", "Recall@100", "MRR@10", "MAP@100", "P@10"]
RESULTS_DIR = "results"


def run(model, queries, k=100):
    """{query_id: {doc_id: score}}; every query is included, even if empty."""
    return {qid: model.search(text, k) for qid, text in queries.items()}


def main():
    qrels = load_qrels()
    queries = load_queries(qrels)
    print(f"Evaluating on {len(queries)} queries\n")

    os.makedirs(f"{RESULTS_DIR}/runs", exist_ok=True)
    rows = []

    for model_class in MODEL_CLASSES:
        # Time building the model (loading the index, encoding, building graphs...)
        start = time.time()
        model = model_class()
        build_time = time.time() - start

        # Time answering all queries
        start = time.time()
        results = run(model, queries)
        search_time = time.time() - start

        # Save the raw run, so it can be analyzed later without rerunning
        with open(f"{RESULTS_DIR}/runs/{model.name}.json", "w") as f:
            json.dump(results, f)

        scores = evaluate(qrels, results)
        empty = sum(1 for r in results.values() if not r)

        row = {"model": model.name}
        row.update({m: scores[m] for m in REPORT_METRICS})
        row.update({
            "empty_queries": empty,
            "build_s": round(build_time, 1),
            "search_s": round(search_time, 1),
        })
        rows.append(row)
        print(f"Done: {model.name} (build {row['build_s']}s, search {row['search_s']}s)")

    # Save the comparison table
    with open(f"{RESULTS_DIR}/metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Print it
    header = f"{'model':<22}" + "".join(f"{m:>12}" for m in REPORT_METRICS) + f"{'empty':>8}{'build':>9}{'search':>9}"
    print("\n" + header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['model']:<22}"
            + "".join(f"{row[m]:>12.4f}" for m in REPORT_METRICS)
            + f"{row['empty_queries']:>8}{row['build_s']:>8}s{row['search_s']:>8}s"
        )


if __name__ == "__main__":
    main()