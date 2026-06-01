import os
import json
import numpy as np

WEAVIATE_URL = os.environ.get("WEAVIATE_URL", "http://localhost:8080")


def create_schema(client):
    existing = [c["class"] for c in client.schema.get().get("classes", [])]
    if "Post" in existing:
        client.schema.delete_class("Post")

    client.schema.create_class({
        "class": "Post",
        "vectorizer": "none",
        "vectorIndexConfig": {"distance": "cosine"},
        "properties": [
            {
                "name": "doc_id",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field",
            },
            {
                "name": "subset",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field",
            },
            {
                "name": "title",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word",
            },
            {
                "name": "question_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word",
            },
            {
                "name": "answer_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word",
            },
            {
                "name": "text",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": False,
                "tokenization": "word",
            },
        ],
    })


def index_corpus(client, corpus_path: str, embedder) -> int:
    rows = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    texts = [r["text"] for r in rows]
    vectors = embedder.encode(texts, batch_size=64, show_progress_bar=True)

    with client.batch as batch:
        batch.batch_size = 100
        for row, vec in zip(rows, vectors):
            batch.add_data_object(
                data_object={
                    "doc_id":        row["id"],
                    "subset":        row["subset"],
                    "title":         row.get("title", ""),
                    "question_text": row.get("question_text", ""),
                    "answer_text":   row.get("answer_text", ""),
                    "text":          row.get("text", ""),
                },
                class_name="Post",
                vector=vec.tolist(),
            )

    result = (
        client.query
        .aggregate("Post")
        .with_meta_count()
        .do()
    )
    count = (
        result
        .get("data", {})
        .get("Aggregate", {})
        .get("Post", [{}])[0]
        .get("meta", {})
        .get("count", 0)
    )
    return int(count)


def bm25_search(client, query: str, k: int) -> list:
    resp = (
        client.query
        .get("Post", ["doc_id"])
        .with_bm25(query=query, properties=["title", "question_text", "answer_text"])
        .with_limit(k)
        .do()
    )
    hits = resp.get("data", {}).get("Get", {}).get("Post", [])
    return [h["doc_id"] for h in hits]


def dense_search(client, query: str, k: int, embedder) -> list:
    qv = embedder.encode(query).tolist()
    resp = (
        client.query
        .get("Post", ["doc_id"])
        .with_near_vector({"vector": qv})
        .with_limit(k)
        .do()
    )
    hits = resp.get("data", {}).get("Get", {}).get("Post", [])
    return [h["doc_id"] for h in hits]


def hybrid_search(client, query: str, k: int, embedder, alpha: float = 0.5) -> list:
    qv = embedder.encode(query).tolist()
    resp = (
        client.query
        .get("Post", ["doc_id"])
        .with_hybrid(query=query, vector=qv, alpha=alpha)
        .with_limit(k)
        .do()
    )
    hits = resp.get("data", {}).get("Get", {}).get("Post", [])
    return [h["doc_id"] for h in hits]


def evaluate_retriever(eval_path: str, search_fn, k_values=(5, 10)) -> dict:
    pairs = []
    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))

    max_k = max(k_values)

    hits_at = {k: 0 for k in k_values}
    mrr_total = 0.0

    by_type = {}

    for pair in pairs:
        query      = pair["query"]
        gold       = pair["gold_doc_id"]
        qtype      = pair.get("query_type", "unknown")

        results = search_fn(query, max_k)

        for k in k_values:
            if gold in results[:k]:
                hits_at[k] += 1

        if gold in results:
            rank = results.index(gold) + 1
            mrr_total += 1.0 / rank

        if qtype not in by_type:
            by_type[qtype] = {k: 0 for k in k_values}
            by_type[qtype]["mrr"] = 0.0
            by_type[qtype]["count"] = 0

        by_type[qtype]["count"] += 1
        for k in k_values:
            if gold in results[:k]:
                by_type[qtype][k] += 1
        if gold in results:
            rank = results.index(gold) + 1
            by_type[qtype]["mrr"] += 1.0 / rank

    n = len(pairs)

    by_type_out = {}
    for qtype, vals in by_type.items():
        c = vals["count"]
        by_type_out[qtype] = {
            **{f"recall@{k}": round(vals[k] / c, 4) for k in k_values},
            "mrr": round(vals["mrr"] / c, 4),
        }

    return {
        **{f"recall@{k}": round(hits_at[k] / n, 4) for k in k_values},
        "mrr":     round(mrr_total / n, 4),
        "by_type": by_type_out,
    }