# """
# index_builder.py
# Builds the full RAG pipeline from a PDF file.
# Call once at startup; returns a ready-to-use RAGPipeline.
# """

# from ingestion.loader import load_pdf
# from ingestion.chunking import chunk_docs
# from ingestion.embeddings import get_embeddings
# from retriever.faiss_store import FAISSStore
# from retriever.bm25_store import BM25Store
# from retriever.hybrid_retriever import HybridRetriever
# from reranker.cross_encoder import Reranker
# from pipeline.rag_pipeline import RAGPipeline
# from llm.gemini import generate_answer
# from stt import transcribe_audio
# from tts import synthesize_speech


# def build_index(pdf_path: str) -> RAGPipeline:
#     """
#     Load PDF → chunk → embed → build FAISS + BM25 stores
#     → return a wired-up RAGPipeline.
#     """
#     # Import here (not at module level) to break the circular import chain
#     from llm.gemini import generate_answer
 
#     print(f"[index_builder] Loading PDF: {pdf_path}")
#     docs = load_pdf(pdf_path)
#     chunks = chunk_docs(docs)
 
#     texts = [c.page_content for c in chunks]
#     print(f"[index_builder] {len(texts)} chunks created.")
 
#     # Embeddings
#     print("[index_builder] Computing embeddings …")
#     embeddings = get_embeddings(texts)
#     dim = embeddings.shape[1]
 
#     # FAISS
#     faiss_store = FAISSStore(dim)
#     faiss_store.add(embeddings, texts)
 
#     # BM25
#     bm25_store = BM25Store(texts)
 
#     # Retriever
#     retriever = HybridRetriever(
#         faiss_store=faiss_store,
#         bm25_store=bm25_store,
#         embed_fn=get_embeddings,
#     )
 
#     # Reranker
#     reranker = Reranker()
 
#     # Pipeline
#     rag = RAGPipeline(
#         retriever=retriever,
#         reranker=reranker,
#         llm=generate_answer,
#     )
 
#     print("[index_builder] Pipeline ready.")
#     return rag

"""
index_builder.py
Builds the full RAG pipeline from a PDF file.
Call once at startup; returns a ready-to-use RAGPipeline.
"""

from ingestion.loader import load_pdf
from ingestion.chunking import chunk_docs
from ingestion.embeddings import get_embeddings
from retriever.faiss_store import FAISSStore
from retriever.bm25_store import BM25Store
from retriever.hybrid_retriever import HybridRetriever
from reranker.cross_encoder import Reranker
from pipeline.rag_pipeline import RAGPipeline
from llm.gemini import generate_answer


def build_index(pdf_path: str) -> RAGPipeline:
    """
    Load PDF → chunk → embed → build FAISS + BM25 stores
    → return a wired-up RAGPipeline.
    """
    print(f"[index_builder] Loading PDF: {pdf_path}")
    docs   = load_pdf(pdf_path)
    chunks = chunk_docs(docs)
    texts  = [c.page_content for c in chunks]
    print(f"[index_builder] {len(texts)} chunks created.")

    # Embeddings
    print("[index_builder] Computing embeddings …")
    embeddings = get_embeddings(texts)
    dim = embeddings.shape[1]

    # FAISS
    faiss_store = FAISSStore(dim)
    faiss_store.add(embeddings, texts)

    # BM25
    bm25_store = BM25Store(texts)

    # Hybrid retriever with RRF fusion
    retriever = HybridRetriever(
        faiss_store=faiss_store,
        bm25_store=bm25_store,
        embed_fn=get_embeddings,
    )

    # Reranker
    reranker = Reranker()

    # Pipeline
    rag = RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        llm=generate_answer,
    )

    print("[index_builder] Pipeline ready.")
    return rag