# import streamlit as st
# import os

# # ----------- RAG IMPORTS -----------
# from ingestion.loader import load_pdf
# from ingestion.chunking import chunk_docs
# from ingestion.embeddings import get_embeddings

# from retriever.faiss_store import FAISSStore
# from retriever.bm25_store import BM25Store
# from retriever.hybrid_retriever import HybridRetriever

# from reranker.cross_encoder import Reranker
# from llm.gemini import generate_answer
# from pipeline.rag_pipeline import RAGPipeline

# # ----------- VOICE IMPORTS -----------
# from audio_recorder_streamlit import audio_recorder
# from stt import transcribe_audio
# from tts import speak

# # ---------- PAGE CONFIG ----------
# st.set_page_config(page_title="Bakery Chatbot", layout="wide")

# st.title("🎂 Bakery Chatbot (RAG + FAISS + BM25 + Groq)")

# # ---------- LOAD PIPELINE ----------
# @st.cache_resource
# def load_pipeline():
#     file_path = os.path.join("data", "Bakery_Chatbot_FAQ.pdf")

#     docs = load_pdf(file_path)
#     chunks = chunk_docs(docs)
#     texts = [doc.page_content for doc in chunks]

#     embeddings = get_embeddings(texts)

#     faiss_store = FAISSStore(dim=len(embeddings[0]))
#     faiss_store.add(embeddings, texts)

#     bm25_store = BM25Store(texts)

#     retriever = HybridRetriever(faiss_store, bm25_store, get_embeddings)

#     reranker = Reranker()

#     rag = RAGPipeline(retriever, reranker, generate_answer)

#     return rag

# rag = load_pipeline()

# # ---------- SESSION STATE ----------
# if "messages" not in st.session_state:
#     st.session_state.messages = []

# # ---------- DISPLAY CHAT HISTORY ----------
# for msg in st.session_state.messages:
#     with st.chat_message(msg["role"]):
#         st.markdown(msg["content"])

# # ---------- SIDEBAR VOICE INPUT ----------
# st.sidebar.title("🎤 Voice Input")

# audio_bytes = audio_recorder()

# voice_query = None

# if audio_bytes:
#     st.sidebar.success("Audio recorded!")

#     try:
#         voice_query = transcribe_audio(audio_bytes)
#         st.sidebar.write("📝 You said:", voice_query)
#     except Exception as e:
#         st.sidebar.error(f"STT Error: {e}")

# # ---------- TEXT INPUT ----------
# text_query = st.chat_input("Ask about cakes...")

# # ---------- PRIORITY: voice > text ----------
# query = voice_query if voice_query else text_query

# # ---------- MAIN CHAT ----------
# if query and query.strip() != "":

#     # Save user message
#     st.session_state.messages.append({"role": "user", "content": query})

#     with st.chat_message("user"):
#         st.markdown(query)

#     # Generate answer
#     with st.spinner("Thinking..."):
#         try:
#             answer = rag.run(query)
#         except Exception as e:
#             answer = f"Error: {str(e)}"

#     # Show assistant response
#     with st.chat_message("assistant"):
#         st.markdown(answer)

#         # 🔊 TEXT TO SPEECH
#         try:
#             audio_output = speak(answer)
#             st.audio(audio_output, format="audio/mp3")
#         except Exception as e:
#             st.warning(f"TTS Error: {e}")

#     # Save assistant message
#     st.session_state.messages.append({"role": "assistant", "content": answer})

"""
streamlit_app.py — Sweet Sensations Bakery Chatbot
Beautiful cake-world UI with voice input/output, RAG pipeline.
"""

import streamlit as st
import os
import base64

# ── Page config (MUST be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="Sweet Sensations Bakery",
    page_icon="🎂",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject custom CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,700;1,400&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Root Variables ── */
:root {
    --cream:        #FDF6EC;
    --warm-white:   #FFFBF5;
    --blush:        #F2C4CE;
    --rose:         #E8819A;
    --deep-rose:    #C75B7A;
    --caramel:      #D4915A;
    --gold:         #E8B86D;
    --chocolate:    #5C3317;
    --dark:         #2D1B0E;
    --soft-shadow:  rgba(93,51,23,0.12);
    --card-bg:      rgba(255,248,240,0.92);
}

/* ── Global Reset ── */
html, body, [data-testid="stAppViewContainer"] {
    background: var(--cream) !important;
    font-family: 'DM Sans', sans-serif !important;
    color: var(--dark) !important;
}

/* ── Animated background blobs ── */
[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed;
    top: -120px; right: -120px;
    width: 480px; height: 480px;
    background: radial-gradient(circle, #F2C4CE55 0%, transparent 70%);
    border-radius: 50%;
    pointer-events: none;
    z-index: 0;
    animation: float1 8s ease-in-out infinite;
}
[data-testid="stAppViewContainer"]::after {
    content: '';
    position: fixed;
    bottom: -80px; left: -80px;
    width: 360px; height: 360px;
    background: radial-gradient(circle, #E8B86D44 0%, transparent 70%);
    border-radius: 50%;
    pointer-events: none;
    z-index: 0;
    animation: float2 10s ease-in-out infinite;
}
@keyframes float1 { 0%,100%{transform:translate(0,0)} 50%{transform:translate(-20px,20px)} }
@keyframes float2 { 0%,100%{transform:translate(0,0)} 50%{transform:translate(20px,-15px)} }

/* ── Main content area ── */
[data-testid="stMain"] { background: transparent !important; position: relative; z-index: 1; }
[data-testid="block-container"] { padding-top: 1.5rem !important; padding-bottom: 6rem !important; }

/* ── Header ── */
.bakery-header {
    text-align: center;
    padding: 2rem 1rem 1rem;
    margin-bottom: 0.5rem;
}
.bakery-header h1 {
    font-family: 'Playfair Display', serif !important;
    font-size: clamp(2rem, 4vw, 3.2rem) !important;
    font-weight: 700 !important;
    background: linear-gradient(135deg, var(--chocolate) 0%, var(--deep-rose) 50%, var(--caramel) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.2;
    margin: 0 0 0.4rem;
}
.bakery-header .tagline {
    font-family: 'Playfair Display', serif;
    font-style: italic;
    color: var(--deep-rose);
    font-size: 1rem;
    letter-spacing: 0.04em;
    opacity: 0.85;
}
.bakery-divider {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.75rem;
    margin: 0.5rem auto 1.5rem;
    color: var(--gold);
    font-size: 1.1rem;
    letter-spacing: 0.3em;
}

/* ── Chat container ── */
.chat-container {
    max-width: 780px;
    margin: 0 auto;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0.25rem 0 !important;
}

/* User bubble */
[data-testid="stChatMessage"][data-testid*="user"] .stMarkdown,
div[data-testid="stChatMessageContent"]:has(+ [data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(135deg, var(--deep-rose), var(--rose)) !important;
    color: white !important;
    border-radius: 20px 20px 4px 20px !important;
    padding: 0.85rem 1.2rem !important;
    box-shadow: 0 4px 16px rgba(200,91,122,0.25) !important;
    max-width: 75%;
    margin-left: auto !important;
}

/* Assistant bubble */
[data-testid="stChatMessage"] .stMarkdown p {
    margin: 0 !important;
    line-height: 1.65;
}

/* Avatar styling */
[data-testid="stChatMessageAvatarUser"] {
    background: linear-gradient(135deg, var(--deep-rose), var(--rose)) !important;
    border-radius: 50% !important;
}
[data-testid="stChatMessageAvatarAssistant"] {
    background: linear-gradient(135deg, var(--gold), var(--caramel)) !important;
    border-radius: 50% !important;
}

/* ── Chat input ── */
[data-testid="stChatInputContainer"] {
    background: var(--warm-white) !important;
    border: 2px solid var(--blush) !important;
    border-radius: 24px !important;
    box-shadow: 0 4px 24px var(--soft-shadow) !important;
    padding: 0.25rem 0.5rem !important;
    transition: border-color 0.2s, box-shadow 0.2s;
    max-width: 780px;
    margin: 0 auto;
}
[data-testid="stChatInputContainer"]:focus-within {
    border-color: var(--rose) !important;
    box-shadow: 0 4px 32px rgba(200,91,122,0.2) !important;
}
[data-testid="stChatInputContainer"] textarea {
    font-family: 'DM Sans', sans-serif !important;
    color: var(--dark) !important;
    font-size: 0.95rem !important;
    background: transparent !important;
    caret-color: var(--deep-rose);
}
[data-testid="stChatInputContainer"] textarea::placeholder {
    color: var(--caramel) !important;
    opacity: 0.7;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--chocolate) 0%, #3D2010 100%) !important;
    border-right: none !important;
}
[data-testid="stSidebar"] * { color: var(--cream) !important; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] .sidebar-title {
    font-family: 'Playfair Display', serif !important;
    color: var(--gold) !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdown"] p {
    color: #F5E6D0 !important;
    font-size: 0.88rem;
    line-height: 1.6;
}

/* Sidebar divider */
[data-testid="stSidebar"] hr {
    border-color: rgba(232,184,109,0.25) !important;
    margin: 1rem 0 !important;
}

/* Sidebar buttons */
[data-testid="stSidebar"] [data-testid="stButton"] button {
    background: linear-gradient(135deg, var(--deep-rose), var(--rose)) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    width: 100% !important;
    padding: 0.6rem 1rem !important;
    transition: transform 0.15s, box-shadow 0.15s;
    cursor: pointer;
}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 16px rgba(200,91,122,0.4) !important;
}

/* ── Status/info boxes ── */
[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: rgba(232,184,109,0.15) !important;
    border: 1px solid rgba(232,184,109,0.3) !important;
    border-radius: 10px !important;
    color: var(--gold) !important;
}

/* ── Spinner ── */
[data-testid="stSpinner"] { color: var(--deep-rose) !important; }

/* ── Audio player ── */
audio {
    border-radius: 12px !important;
    background: var(--cream) !important;
    width: 100%;
    margin-top: 0.5rem;
    accent-color: var(--deep-rose);
}

/* ── Scroll styling ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--blush); border-radius: 3px; }

/* ── Welcome card ── */
.welcome-card {
    background: var(--card-bg);
    border: 1.5px solid rgba(242,196,206,0.5);
    border-radius: 20px;
    padding: 1.5rem 2rem;
    margin: 0 auto 1.5rem;
    max-width: 780px;
    box-shadow: 0 8px 32px var(--soft-shadow);
    backdrop-filter: blur(8px);
}
.welcome-card h3 {
    font-family: 'Playfair Display', serif;
    color: var(--chocolate);
    margin: 0 0 0.75rem;
    font-size: 1.15rem;
}
.faq-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.75rem;
}
.chip {
    background: linear-gradient(135deg, #FDF0E8, #FBDDE6);
    border: 1px solid var(--blush);
    border-radius: 20px;
    padding: 0.35rem 0.9rem;
    font-size: 0.82rem;
    color: var(--deep-rose);
    cursor: pointer;
    transition: all 0.2s;
    white-space: nowrap;
}
.chip:hover {
    background: linear-gradient(135deg, var(--rose), var(--deep-rose));
    color: white;
    border-color: var(--deep-rose);
    transform: translateY(-1px);
    box-shadow: 0 3px 10px rgba(200,91,122,0.3);
}

/* ── Sidebar info pill ── */
.info-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(232,184,109,0.18);
    border: 1px solid rgba(232,184,109,0.35);
    border-radius: 20px;
    padding: 0.3rem 0.8rem;
    font-size: 0.8rem;
    color: var(--gold) !important;
    margin-bottom: 0.4rem;
}

/* ── Message time stamp ── */
.msg-time {
    font-size: 0.7rem;
    opacity: 0.5;
    margin-top: 0.15rem;
    text-align: right;
}

/* Thinking indicator */
.thinking-dots span {
    display: inline-block;
    width: 8px; height: 8px;
    background: var(--rose);
    border-radius: 50%;
    margin: 0 2px;
    animation: bounce 1.2s ease-in-out infinite;
}
.thinking-dots span:nth-child(2) { animation-delay: 0.2s; }
.thinking-dots span:nth-child(3) { animation-delay: 0.4s; }
@keyframes bounce { 0%,80%,100%{transform:scale(0.6);opacity:0.5} 40%{transform:scale(1);opacity:1} }

/* ── Responsive ── */
@media (max-width: 640px) {
    [data-testid="block-container"] { padding: 0.5rem 0.5rem 6rem !important; }
    .welcome-card { padding: 1rem 1.2rem; }
}
</style>
""", unsafe_allow_html=True)

# ── RAG imports ───────────────────────────────────────────────────────────────
from ingestion.loader import load_pdf
from ingestion.chunking import chunk_docs
from ingestion.embeddings import get_embeddings
from retriever.faiss_store import FAISSStore
from retriever.bm25_store import BM25Store
from retriever.hybrid_retriever import HybridRetriever
from reranker.cross_encoder import Reranker
from llm.gemini import generate_answer
from pipeline.rag_pipeline import RAGPipeline

# ── Voice imports ─────────────────────────────────────────────────────────────
from audio_recorder_streamlit import audio_recorder
from stt import transcribe_audio
from tts import speak


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="bakery-header">
    <h1>🎂 Sweet Sensations Bakery</h1>
    <p class="tagline">Where every question deserves a sweet answer</p>
</div>
<div class="bakery-divider">✦ ✦ ✦</div>
""", unsafe_allow_html=True)


# ── Load RAG Pipeline ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_pipeline():
    file_path = os.path.join("data", "Bakery_Chatbot_FAQ.pdf")
    with st.spinner("🎂 Warming up the ovens... (Loading AI pipeline)"):
        docs   = load_pdf(file_path)
        chunks = chunk_docs(docs)
        texts  = [doc.page_content for doc in chunks]

        embeddings  = get_embeddings(texts)
        faiss_store = FAISSStore(dim=len(embeddings[0]))
        faiss_store.add(embeddings, texts)

        bm25_store  = BM25Store(texts)
        retriever   = HybridRetriever(faiss_store, bm25_store, get_embeddings)
        reranker    = Reranker()

    return RAGPipeline(retriever, reranker, generate_answer)


rag = load_pipeline()

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = None

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <h2 style="font-family:'Playfair Display',serif; color:#E8B86D;
               margin-bottom:0.25rem; font-size:1.4rem;">
        🎤 Voice Assistant
    </h2>
    <p style="color:#F5E6D0; font-size:0.82rem; margin-bottom:1rem; opacity:0.8;">
        Tap the mic, speak your question, and let Sweetie answer!
    </p>
    """, unsafe_allow_html=True)

    # Voice recorder
    audio_bytes = audio_recorder(
        text="",
        recording_color="#E8819A",
        neutral_color="#E8B86D",
        icon_name="microphone",
        icon_size="2x",
        pause_threshold=2.0,   # shorter pause = faster response
    )

    st.markdown("<hr/>", unsafe_allow_html=True)

    # FAQ quick-tips in sidebar
    st.markdown("""
    <h3 style="font-family:'Playfair Display',serif; color:#E8B86D;
               font-size:1rem; margin-bottom:0.5rem;">
        🍰 Things to Ask
    </h3>
    """, unsafe_allow_html=True)

    sidebar_tips = [
        "What cakes do you offer?",
        "Do you make eggless cakes?",
        "Can I get a custom cake?",
        "How do I place an order?",
        "What are your cake prices?",
        "Do you deliver same-day?",
    ]
    for tip in sidebar_tips:
        st.markdown(f'<p style="color:#F5E6D0; font-size:0.82rem; padding:0.2rem 0; opacity:0.85;">• {tip}</p>',
                    unsafe_allow_html=True)

    st.markdown("<hr/>", unsafe_allow_html=True)

    # Clear chat button
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_audio_hash = None
        st.rerun()

    st.markdown("""
    <div style="margin-top:1.5rem; text-align:center; opacity:0.5;
                font-size:0.72rem; color:#F5E6D0; font-style:italic;">
        Powered by RAG · Groq · Whisper
    </div>
    """, unsafe_allow_html=True)


# ── Welcome card (shown only when chat is empty) ──────────────────────────────
if not st.session_state.messages:
    st.markdown("""
    <div class="welcome-card">
        <h3>👋 Welcome to Sweet Sensations Bakery!</h3>
        <p style="color:#5C3317; font-size:0.9rem; line-height:1.7; margin:0 0 0.5rem;">
            I'm <strong>Sweetie</strong>, your personal bakery assistant 🎂
            Ask me anything about our cakes, orders, delivery, prices, and more!
            You can also use voice input from the sidebar.
        </p>
        <div class="faq-chips">
            <span class="chip">🎂 What cakes do you have?</span>
            <span class="chip">🥚 Eggless options?</span>
            <span class="chip">💰 Prices?</span>
            <span class="chip">🚚 Same-day delivery?</span>
            <span class="chip">🎨 Custom cakes?</span>
            <span class="chip">📱 How to order?</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── Chat history display ──────────────────────────────────────────────────────
for msg in st.session_state.messages:
    avatar = "🧁" if msg["role"] == "user" else "🎂"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if "audio" in msg and msg["audio"]:
            st.audio(msg["audio"], format="audio/mp3")


# ── Voice input processing ────────────────────────────────────────────────────
voice_query = None
if audio_bytes:
    audio_hash = hash(audio_bytes)
    if audio_hash != st.session_state.last_audio_hash:
        st.session_state.last_audio_hash = audio_hash
        with st.sidebar:
            with st.spinner("🎙️ Transcribing..."):
                try:
                    voice_query = transcribe_audio(audio_bytes)
                    if voice_query:
                        st.success(f"📝 **You said:** {voice_query}")
                    else:
                        st.warning("Couldn't make that out — try speaking clearly.")
                except Exception as e:
                    st.error(f"STT Error: {e}")

# ── Text input ────────────────────────────────────────────────────────────────
text_query = st.chat_input("Ask Sweetie anything about our bakery... 🍰")

# ── Resolve query (voice takes priority) ─────────────────────────────────────
query = voice_query if voice_query else text_query

# ── Main chat handler ─────────────────────────────────────────────────────────
if query and query.strip():
    query = query.strip()

    # Add user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user", avatar="🧁"):
        st.markdown(query)

    # Generate answer
    with st.chat_message("assistant", avatar="🎂"):
        with st.spinner(""):
            st.markdown("""
            <div class="thinking-dots">
                <span></span><span></span><span></span>
            </div>
            """, unsafe_allow_html=True)

            try:
                answer = rag.run(query)
            except Exception as e:
                answer = f"Oops, something went a bit sideways! 😔 Please try again. *(Error: {e})*"

        st.markdown(answer)

        # TTS
        audio_out = b""
        try:
            audio_out = speak(answer)
            if audio_out:
                st.audio(audio_out, format="audio/mp3")
        except Exception as e:
            st.caption(f"🔇 Audio unavailable: {e}")

    # Save assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "audio": audio_out if audio_out else None,
    })