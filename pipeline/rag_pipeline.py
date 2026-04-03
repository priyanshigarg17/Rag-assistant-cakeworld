# """
# rag_pipeline.py — Updated with semantic fallback + out-of-scope guard.
# """


# class RAGPipeline:
#     def __init__(self, retriever, reranker, llm):
#         self.retriever = retriever
#         self.reranker = reranker
#         self.llm = llm

#     def run(self, query: str) -> str:
#         query = (query or "").strip()

#         if not query:
#             return "I didn't catch that — could you please repeat your question?"

#         # ── Step 1: Retrieve ──────────────────────────────────────────────
#         docs = self.retriever.retrieve(query)

#         # ── Step 2: Rerank ────────────────────────────────────────────────
#         if docs:
#             reranked_docs = self.reranker.rerank(query, docs)
#         else:
#             reranked_docs = []

#         # ── Step 3: Generate (always pass query to LLM) ───────────────────
#         # Even with no docs we still call the LLM so it can:
#         #   - politely say it doesn't have info and suggest contacting the bakery
#         #   - answer general conversational questions (greetings, thanks, etc.)
#         #
#         # We signal "no context found" with a sentinel passage so the LLM
#         # can craft a graceful reply rather than hallucinating.
#         if reranked_docs:
#             context_passages = reranked_docs
#         else:
#             context_passages = [
#                 "NO_CONTEXT: No relevant information was found in the FAQ "
#                 "for this query. Politely let the customer know and suggest "
#                 "they contact Sweet Sensations Bakery directly."
#             ]

#         answer = self.llm(query, context_passages)
#         return answer

"""
rag_pipeline.py — Fixed with greeting/small-talk bypass + intent guard.

Greetings and conversational messages skip retrieval entirely and go
straight to the LLM with a NO_CONTEXT signal, so they're answered
naturally without wasting retrieval time.
"""

import re

# Patterns that don't need RAG retrieval
_CONVERSATIONAL_PATTERNS = re.compile(
    r"^\s*(hi+|hey+|hello+|howdy|good\s*(morning|afternoon|evening|night)|"
    r"how are you|how('?re| are) (you|things)|what('?s| is) up|sup|"
    r"thank(s| you)|bye|goodbye|see you|take care|cheers|ok|okay|alright|"
    r"cool|great|perfect|awesome|wonderful|sounds good|got it|understood|"
    r"yes|no|sure|absolutely|of course|please|sorry|excuse me|"
    r"who are you|what are you|what can you do|help me)\W*$",
    re.IGNORECASE,
)


class RAGPipeline:
    def __init__(self, retriever, reranker, llm):
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm

    def run(self, query: str) -> str:
        query = (query or "").strip()

        if not query:
            return "I didn't catch that — could you please repeat your question? 😊"

        # ── Shortcut: conversational / greeting messages ─────────────────
        # Skip retrieval entirely — they don't need FAQ context
        if _CONVERSATIONAL_PATTERNS.match(query):
            return self.llm(
                query,
                ["NO_CONTEXT: This is a greeting or conversational message. "
                 "Respond warmly and naturally as Sweetie."]
            )

        # ── Step 1: Retrieve ─────────────────────────────────────────────
        docs = self.retriever.retrieve(query)

        # ── Step 2: Rerank ───────────────────────────────────────────────
        if docs:
            reranked_docs = self.reranker.rerank(query, docs)
        else:
            reranked_docs = []

        # ── Step 3: Generate ─────────────────────────────────────────────
        if reranked_docs:
            context_passages = reranked_docs
        else:
            context_passages = [
                "NO_CONTEXT: No relevant information was found in the bakery FAQ. "
                "Politely let the customer know and suggest they contact "
                "Sweet Sensations Bakery directly."
            ]

        return self.llm(query, context_passages)