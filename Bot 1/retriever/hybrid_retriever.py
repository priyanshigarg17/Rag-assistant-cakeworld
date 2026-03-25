class HybridRetriever:
    def __init__(self, faiss_store, bm25_store, embed_fn):
        self.faiss = faiss_store
        self.bm25 = bm25_store
        self.embed_fn = embed_fn

    def retrieve(self, query, k=5):
        if not query or query.strip() == "":
            return []

        query_emb = self.embed_fn([str(query)])[0]

        faiss_results = self.faiss.search(query_emb, k)
        bm25_results = self.bm25.search(query, k)

        # Convert all to plain strings and deduplicate while preserving order
        seen = set()
        combined = []
        for doc in faiss_results + bm25_results:
            doc_str = str(doc)
            if doc_str not in seen:
                seen.add(doc_str)
                combined.append(doc_str)

        return combined[:k]