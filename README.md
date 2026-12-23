# Information Retrieval: Retrieval Models & RAG

Lab assignment for the **Information Retrieval** course (CEID, University of Patras, winter semester 2026–2027).

The project builds an information retrieval system on top of **Elasticsearch**, compares probabilistic, vector-space, graph-based and neural retrieval models on the same collection, and (Part 3) uses the retrieval results in a Retrieval-Augmented Generation (RAG) system.

| Part | Description | Status |
|---|---|---|
| 1 | Store the collection and a custom inverted index in Elasticsearch | ✅ Done |
| 2 | Retrieval models & experimental evaluation | ✅ Done |
| 3 | RAG system with a local LLM (Ollama) and a UI | 🚧 In progress |

---

## Dataset

We use **SciFact** from the [BEIR](https://github.com/beir-cellar/beir) benchmark instead of Cystic Fibrosis (the assignment allows BEIR collections > 5 MB with > 1000 documents and relevance judgments).

| | |
|---|---|
| Documents | 5,183 scientific abstracts (`dataset/corpus.jsonl`, ~8 MB) |
| Queries | 1,109 scientific claims (`dataset/queries.jsonl`) |
| Relevance judgments | `dataset/qrels/test.tsv` (300 queries, used for evaluation), `dataset/qrels/train.tsv` |

The dataset is included in the repository, so no download is needed.

---

## Project structure

```
.
├── dataset/                      # SciFact (BEIR format)
│   ├── corpus.jsonl
│   ├── queries.jsonl
│   └── qrels/{test,train}.tsv
├── src/
│   ├── es_client.py              # Elasticsearch connection (reads .env)
│   ├── preprocessing.py          # Shared preprocessing: lowercase, tokenize, stopwords, Porter stemming
│   ├── data/
│   │   └── loaders.py            # Load qrels, queries, documents and the inverted index from ES
│   ├── indexing/
│   │   ├── load_corpus.py        # Step 1: corpus.jsonl -> ES index `scifact_docs`
│   │   ├── inverce_index.py      # Step 2: custom inverted index + statistics -> ES
│   │   └── embeddings.py         # Step 3: MiniLM document embeddings -> ES
│   ├── models/
│   │   ├── base.py               # Common interface: search(query, k) -> {doc_id: score}
│   │   ├── bm25.py               # Okapi BM25 (own implementation)
│   │   ├── vsm.py                # Vector Space Model, TF-IDF + cosine (own implementation)
│   │   ├── library_bm25.py       # Okapi BM25 (rank_bm25)
│   │   ├── library_vsm.py        # VSM (scikit-learn TfidfVectorizer)
│   │   ├── es_bm25.py            # Elasticsearch built-in BM25
│   │   ├── graph_of_words.py     # Graph of Words / TW-IDF (gowpy)
│   │   └── contexual_embeddings.py  # Dense retrieval (sentence-transformers)
│   └── evaluation/
│       ├── metrics.py            # Metrics via BEIR / pytrec_eval
│       └── run_experiment.py     # Runs and evaluates all models
├── results/
│   ├── metrics.csv               # Comparison table
│   └── runs/                     # Raw ranked results per model (JSON)
└── requirements.txt
```

---

## Requirements

- **Python 3.15** (the project was developed with 3.15.2)
- **Elasticsearch 9.x**, running locally
- ~2 GB of free disk space (PyTorch and the sentence-transformers model)
- Runs on CPU; no GPU needed

---

## Installation

### 1. Clone the repository and create a virtual environment

```bash
git clone <repository-url>
cd Information-Retrival

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start Elasticsearch

The easiest way is Elastic's official local setup script (requires Docker):

```bash
curl -fsSL https://elastic.co/start-local | sh
```

This starts Elasticsearch at `http://localhost:9200` and creates a folder `elastic-start-local/` whose `.env` file contains the URL and an API key.

### 3. Configure the connection

Create a `.env` file in the **project root**:

```env
ES_LOCAL_URL=http://localhost:9200
ES_LOCAL_API_KEY=<your-api-key>
```

You can copy both values from `elastic-start-local/.env`. `.env` is git-ignored and is never committed.

Check the connection:

```bash
python -m src.es_client
```

This should print the cluster info.

---

## Usage

> **Run every command from the project root** with `python -m ...`, so that `src.*` imports and the relative `dataset/` path resolve correctly.

### Part 1: Store the collection and build the index

Run these once, in this order:

```bash
# 1. Load the 5,183 documents into Elasticsearch (index: scifact_docs)
python -m src.indexing.load_corpus

# 2. Build the custom inverted index and store it in Elasticsearch
python -m src.indexing.inverce_index

# 3. Encode every document with MiniLM and store the vectors in Elasticsearch
python -m src.indexing.embeddings
```

Each script deletes and recreates its index, so re-running is safe.

Reading the corpus from disk happens **only in step 1**. Every later step and every model reads documents and index data from Elasticsearch, which is the single data source, as the assignment requires.

#### Elasticsearch indices

| Index | Contents |
|---|---|
| `scifact_docs` | Raw documents (`title`, `text`) |
| `scifact_inverted_index` | One entry per term: `doc_freq`, `idf_vsm`, `idf_bm25`, `postings` (list of `{doc_id, term_freq}`) |
| `scifact_doc_stats` | One entry per document: `length` (BM25) and `vsm_norm` (cosine normalization) |
| `scifact_collection_stats` | `N`, `avg_doc_len`, `vocab_size` |
| `scifact_embeddings` | 384-dimensional `dense_vector` per document (cosine similarity) |

#### Preprocessing

`src/preprocessing.py` is shared by the inverted index and all lexical models, so they are compared on equal terms:
lowercasing → alphanumeric tokenization → removal of scikit-learn English stopwords and 1-character tokens → Porter stemming.

#### Formulas

- **VSM:** `idf = log(N / df)`, weight `w = tf · idf`, score = cosine similarity.
- **BM25:** `idf = log((N − df + 0.5) / (df + 0.5) + 1)` (the Lucene variant, which is always positive), with `k1 = 1.5` and `b = 0.75`.

### Part 2: Retrieval models and evaluation

Run all models and evaluate them on the 300 test queries:

```bash
python -m src.evaluation.run_experiment
```

This writes:
- `results/metrics.csv`: the comparison table
- `results/runs/<model>.json`: the top-100 results per query for each model, `{query_id: {doc_id: score}}`

Each model can also be tried on its own with a sample query:

```bash
python -m src.models.bm25
python -m src.models.vsm
python -m src.models.library_bm25
python -m src.models.library_vsm
python -m src.models.graph_of_words
python -m src.models.contexual_embeddings
```

#### Models

| Model | Implementation | Name in results |
|---|---|---|
| Okapi BM25 | Own, using the inverted index in ES | `okapi_bm25` |
| Okapi BM25 | [rank_bm25](https://github.com/dorianbrown/rank_bm25) `BM25Okapi` (same `k1`, `b`, preprocessing) | `rank_bm25` |
| Okapi BM25 | Elasticsearch built-in (`multi_match` on title + text) | `elasticsearch_bm25` |
| Vector Space Model | Own, using the inverted index in ES | `vsm` |
| Vector Space Model | scikit-learn `TfidfVectorizer` + cosine similarity | `sklearn_tfidf` |
| Graph of Words | [gowpy](https://github.com/GuillaumeDD/gowpy) `TwidfVectorizer` (TW-IDF, window 4, undirected, `b = 0.003`) | `graph_of_words` |
| Contextual embeddings | [sentence-transformers](https://www.sbert.net/) `msmarco-MiniLM-L6-v3` | `dense_minilm` |

#### Metrics

Computed with BEIR's `EvaluateRetrieval` (pytrec_eval):
- **NDCG@10**: ranking quality of the first page (main metric)
- **Recall@100**: how many relevant documents are found at all
- **MRR@10**, **MAP@100**, **P@10**: supporting metrics

#### Results (SciFact test set, 300 queries)

| Model | NDCG@10 | Recall@100 | MRR@10 | MAP@100 | P@10 |
|---|---|---|---|---|---|
| okapi_bm25 (own) | **0.6873** | 0.9260 | **0.6498** | **0.6433** | **0.0910** |
| rank_bm25 | 0.6831 | 0.9327 | 0.6448 | 0.6400 | 0.0903 |
| elasticsearch_bm25 | 0.6537 | 0.8846 | 0.6199 | 0.6113 | 0.0863 |
| sklearn_tfidf | 0.5903 | 0.9266 | 0.5531 | 0.5448 | 0.0817 |
| vsm (own) | 0.5845 | **0.9332** | 0.5396 | 0.5302 | 0.0837 |
| graph_of_words | 0.5490 | 0.8814 | 0.5027 | 0.4993 | 0.0783 |
| dense_minilm | 0.4947 | 0.8359 | 0.4584 | 0.4523 | 0.0720 |

P@10 is low for every model because most SciFact queries have only one or two relevant documents.

---

## Part 3: RAG

🚧 Not yet implemented. Planned: retrieval from Elasticsearch, answer generation with a local LLM through [Ollama](https://ollama.com/) (`qwen2.5:1.5b`), and a Streamlit/Gradio interface.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run from the project root with `python -m src....`, not `python src/...py`. |
| `KeyError: 'ES_LOCAL_URL'` | The `.env` file is missing or not in the project root. |
| `ConnectionError` to Elasticsearch | Make sure Elasticsearch is running (`docker ps`) and the URL and key in `.env` are correct. |
| `NotFoundError: index_not_found_exception` | Run the indexing steps of Part 1 in order. |
| `AttributeError: ... pagerank_numpy` | Already handled in `graph_of_words.py`: gowpy calls a function that newer networkx versions removed, so the code supplies it. |

---

## Team

| Name | Student ID (AM) | Email |
|---|---|---|
| | | |
| | | |
