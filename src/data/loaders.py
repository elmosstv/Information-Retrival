import csv
import json
from elasticsearch import helpers
from src.es_client import get_client

DATASET_DIR = 'dataset'

def load_qrels(split = 'test'):
    qrels = {}
    with open(f'{DATASET_DIR}/qrels/{split}.tsv', 'r') as f:
        reader = csv.reader(f, delimiter='\t')
        next(reader)  # Skip header
        for qid, doc_id, score in reader:
            qrels.setdefault(qid, {})[doc_id] = int(score)
    return qrels

def load_queries(qrels):
    queries = {}
    with open(f'{DATASET_DIR}/queries.jsonl', 'r') as f:
        for line in f:
            q = json.loads(line)
            if q['_id'] in qrels:
                queries[q['_id']] = q['text']
    return queries

def load_documents():
    es = get_client()
    docs = {}
    for hit in helpers.scan(es, index='scifact_docs', query={"query": {"match_all": {}}}):
        src = hit['_source']
        docs[hit['_id']] = src['title'] + " " + src['text']
    return docs

def load_inverted_index():
    es = get_client()
    
    terms = {hit['_id']: hit['_source'] 
        for hit in helpers.scan(es, index='scifact_inverted_index', query={"query": {"match_all": {}}})}
    
    docs_stats = {hit['_id'] : hit['_source']
        for hit in helpers.scan(es, index='scifact_doc_stats', query={"query": {"match_all": {}}})}
    
    coll_stats = es.get(index='scifact_collection_stats', id='scifact')['_source']

    return terms, docs_stats, coll_stats

if __name__ == "__main__":
    qrels = load_qrels()
    queries = load_queries(qrels)
    docs = load_documents()
    terms, doc_stats, coll_stats = load_inverted_index()
    print("qrels:", len(qrels), "| queries:", len(queries), "| docs:", len(docs))
    print("terms:", len(terms), "| doc stats:", len(doc_stats), "| coll:", coll_stats)