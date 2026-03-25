import re

GREETING_PATTERN = re.compile(
    r"^(h+[aeiy]+[y]*|hello|hi+|hey+|howdy|greetings|sup|wassup|namaste|salam)[!?.]*$",
    re.IGNORECASE
)

class RAGPipeline:
    def __init__(self, retriever, reranker, llm):
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm

    def run(self, query):
        clean_query = query.strip()

        # ✅ flan-t5-small is too small for greeting instructions
        # Hardcoded response is best here
        if GREETING_PATTERN.match(clean_query):
            return "Hello! 👋 Welcome to Sweet Sensations Bakery! 🎂 How can I help you today?"

        docs = self.retriever.retrieve(clean_query)

        if not docs:
            return "Sorry, I couldn't find relevant information. Please contact us directly!"

        reranked_docs = self.reranker.rerank(clean_query, docs)

        if not reranked_docs:
            return "Sorry, I couldn't find relevant information. Please contact us directly!"

        return self.llm(clean_query, reranked_docs)