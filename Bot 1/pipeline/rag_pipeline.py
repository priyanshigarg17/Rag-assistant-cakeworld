class RAGPipeline:
    def __init__(self, retriever, reranker, llm):
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm

    def run(self, query):
        docs = self.retriever.retrieve(query)

        if not docs:
            return "Sorry, I couldn't find relevant information."

        reranked_docs = self.reranker.rerank(query, docs)

        if not reranked_docs:
            return "Sorry, I couldn't find relevant information."

        # Pass as list, not joined string
        answer = self.llm(query, reranked_docs)

        return answer