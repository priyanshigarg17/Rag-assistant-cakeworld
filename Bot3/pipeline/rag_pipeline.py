"""
rag_pipeline.py — Updated with semantic fallback + out-of-scope guard.
"""


class RAGPipeline:
    def __init__(self, retriever, reranker, llm):
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm

    def run(self, query: str) -> str:
        query = (query or "").strip()

        if not query:
            return "I didn't catch that — could you please repeat your question?"

        # ── Step 1: Retrieve ──────────────────────────────────────────────
        docs = self.retriever.retrieve(query)

        # ── Step 2: Rerank ────────────────────────────────────────────────
        if docs:
            reranked_docs = self.reranker.rerank(query, docs)
        else:
            reranked_docs = []

        # ── Step 3: Generate (always pass query to LLM) ───────────────────
        # Even with no docs we still call the LLM so it can:
        #   - politely say it doesn't have info and suggest contacting the bakery
        #   - answer general conversational questions (greetings, thanks, etc.)
        #
        # We signal "no context found" with a sentinel passage so the LLM
        # can craft a graceful reply rather than hallucinating.
        if reranked_docs:
            context_passages = reranked_docs
        else:
            context_passages = [
                "NO_CONTEXT: No relevant information was found in the FAQ "
                "for this query. Politely let the customer know and suggest "
                "they contact Sweet Sensations Bakery directly."
            ]

        answer = self.llm(query, context_passages)
        return answer