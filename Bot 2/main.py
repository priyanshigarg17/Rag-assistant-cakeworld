from ingestion.loader import load_pdf
from ingestion.chunking import chunk_docs
from ingestion.embeddings import get_embeddings
from retriever.faiss_store import FAISSStore
from retriever.bm25_store import BM25Store
from retriever.hybrid_retriever import HybridRetriever
from reranker.cross_encoder import Reranker
from pipeline.rag_pipeline import RAGPipeline
from llm.local_llm import generate_answer

# 1. Load and chunk
docs = load_pdf("Bakery_Chatbot_FAQ.pdf")
chunks = chunk_docs(docs)
texts = [chunk.page_content for chunk in chunks]

# 2. Embeddings + stores
embeddings = get_embeddings(texts)
dim = len(embeddings[0])

faiss_store = FAISSStore(dim)
faiss_store.add(embeddings, texts)

bm25_store = BM25Store(texts)

# 3. Retriever + reranker
retriever = HybridRetriever(faiss_store, bm25_store, get_embeddings)
reranker = Reranker()

# 4. Pipeline
pipeline = RAGPipeline(retriever, reranker, generate_answer)

# 5. Query
while True:
    query = input("\nAsk a question (or 'quit'): ")
    if query.lower() == "quit":
        break
    answer = pipeline.run(query)
    print(f"\nAnswer: {answer}")