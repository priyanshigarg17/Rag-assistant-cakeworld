# class HybridRetriever:
#     def __init__(self, faiss_store, bm25_store, embed_fn):
#         self.faiss = faiss_store
#         self.bm25 = bm25_store
#         self.embed_fn = embed_fn

#     def retrieve(self, query, k=5):
#         if not query or query.strip() == "":
#             return []

#         query_emb = self.embed_fn([str(query)])[0]

#         faiss_results = self.faiss.search(query_emb, k)
#         bm25_results = self.bm25.search(query, k)

#         # Convert all to plain strings and deduplicate while preserving order
#         seen = set()
#         combined = []
#         for doc in faiss_results + bm25_results:
#             doc_str = str(doc)
#             if doc_str not in seen:
#                 seen.add(doc_str)
#                 combined.append(doc_str)

#         return combined[:k]

"""
hybrid_retriever.py — FAISS (semantic) + BM25 (keyword) with RRF fusion.

Reciprocal Rank Fusion gives better results than simple concatenation.
"""


class HybridRetriever:
    def __init__(self, faiss_store, bm25_store, embed_fn, rrf_k: int = 60):
        self.faiss = faiss_store
        self.bm25 = bm25_store
        self.embed_fn = embed_fn
        self.rrf_k = rrf_k   # RRF constant (higher = less sensitive to top ranks)

    def retrieve(self, query: str, k: int = 5) -> list:
        if not query or not query.strip():
            return []

        query_emb = self.embed_fn([str(query)])[0]

        faiss_results = self.faiss.search(query_emb, k * 2)  # fetch more, then fuse
        bm25_results = self.bm25.search(query, k * 2)

        # ── Reciprocal Rank Fusion ────────────────────────────────────────
        scores: dict[str, float] = {}

        for rank, doc in enumerate(faiss_results):
            doc_str = str(doc)
            scores[doc_str] = scores.get(doc_str, 0.0) + 1.0 / (self.rrf_k + rank + 1)

        for rank, doc in enumerate(bm25_results):
            doc_str = str(doc)
            scores[doc_str] = scores.get(doc_str, 0.0) + 1.0 / (self.rrf_k + rank + 1)

        # Sort by fused score, return top-k
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[:k]]