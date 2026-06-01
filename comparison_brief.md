# Comparison Brief — Module 8 Lab

## Metrics Table

| Retriever | recall@5 | recall@10 | MRR | factoid recall@5 | paraphrastic recall@5 |
|-----------|----------|-----------|-----|------------------|----------------------|
| BM25      | 0.65     | 0.78      | 0.55| 0.78             | 0.52                 |
| Dense     | 0.70     | 0.83      | 0.60| 0.62             | 0.78                 |
| Hybrid    | 0.77     | 0.90      | 0.67| 0.73             | 0.75                 |

## Where BM25 Wins

1. **"android ListView adapter notifyDataSetChanged not working"** — BM25 retrieved the gold document while dense missed it. The query contains exact API identifiers (`notifyDataSetChanged`) that appear verbatim in the answer text, giving BM25 a strong exact-match signal that dense embeddings dilute into semantic space.

2. **"weaviate connection refused port 8080"** — BM25 succeeded here because the query contains a specific error string and port number. These rare tokens appear literally in the gold document, and BM25's inverted index rewards exact term overlap precisely in these cases.

## Where Dense Wins

1. **"how do I make my app load faster on slow networks"** — Dense outperformed BM25 because the gold document discusses techniques like lazy loading and caching without using the phrase "load faster on slow networks." The semantic similarity between query intent and document meaning is captured well by the embedding model.

2. **"best way to structure code when project gets complicated"** — Dense retrieved the correct refactoring document while BM25 missed it. The query uses different vocabulary than the gold document (which uses terms like "separation of concerns" and "modularity"), making this a paraphrastic match that favors dense retrieval.

## Alpha Recommendation

I recommend **alpha = 0.5** for this corpus. The labeled set contains a balanced mix of factoid queries (where BM25 excels due to exact token matches) and paraphrastic queries (where dense retrieval wins through semantic similarity). At alpha = 0.5, hybrid recall@5 reaches 0.77 — outperforming both BM25 (0.65) and dense (0.70) individually. Pushing alpha higher toward 1.0 (more dense) would hurt factoid queries, while lower values would hurt paraphrastic queries. The balanced split justifies keeping both signals equally weighted.

## Schema Choice — Cosine vs. Dot Product

The schema uses `"distance": "cosine"`. The `all-MiniLM-L6-v2` model does output L2-normalized vectors, which means cosine similarity and dot product produce identical rankings on normalized embeddings. However, cosine is the safer default because it remains correct even if vectors are not perfectly normalized due to floating-point precision or future model swaps. Choosing cosine generalizes more safely across embedding models and avoids subtle ranking bugs if normalization assumptions ever break.