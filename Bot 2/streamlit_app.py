import streamlit as st

from ingestion.loader import load_pdf
from ingestion.chunking import chunk_docs
from ingestion.embeddings import get_embeddings

from retriever.faiss_store import FAISSStore
from retriever.bm25_store import BM25Store
from retriever.hybrid_retriever import HybridRetriever

from reranker.cross_encoder import Reranker
from llm.local_llm import generate_answer
from pipeline.rag_pipeline import RAGPipeline

import os

# ---------- PAGE CONFIG ----------

st.set_page_config(page_title="Bakery Chatbot", layout="wide")

st.title("🎂 Bakery Chatbot (RAG + FAISS + BM25 + Groq)")

# ---------- LOAD DATA (CACHE) ----------

@st.cache_resource
def load_pipeline():
    file_path = os.path.join("data", "Bakery_Chatbot_FAQ.pdf")

    docs = load_pdf(file_path)
    chunks = chunk_docs(docs)
    texts = [doc.page_content for doc in chunks]

    embeddings = get_embeddings(texts)

    faiss_store = FAISSStore(dim=len(embeddings[0]))
    faiss_store.add(embeddings, texts)

    bm25_store = BM25Store(texts)

    retriever = HybridRetriever(faiss_store, bm25_store, get_embeddings)

    reranker = Reranker()

    rag = RAGPipeline(retriever, reranker, generate_answer)

    return rag

rag = load_pipeline()

# ---------- CHAT UI ----------

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input box
query = st.chat_input("Ask about cakes...")

if query and query.strip() != "":                        # ✅ Everything inside this block

    # Show user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):                        # ✅ Indented inside if
        st.markdown(query)

    # Get response
    with st.spinner("Thinking..."):                      # ✅ Indented inside if
        try:
            answer = rag.run(query)
        except Exception as e:
            import traceback
            traceback.print_exc()
            answer = f"Error: {str(e)}"

    # Show bot response
    with st.chat_message("assistant"):                   # ✅ Indented inside if
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})  # ✅ Indented inside if