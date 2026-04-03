# import os
# import json
# import base64
# import asyncio
# import tempfile
# from pathlib import Path
# from contextlib import asynccontextmanager
 
# from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel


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
# from index_builder import build_index

# # ── Global pipeline (loaded once at startup) ─────────────────────────────────
# pipeline: RAGPipeline | None = None
 
# PDF_PATH = os.getenv("PDF_PATH", "data/faq.pdf")
 
 
# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     """Build RAG pipeline once when the server starts."""
#     global pipeline
#     print("[startup] Building RAG index …")
#     pipeline = build_index(PDF_PATH)
#     print("[startup] RAG pipeline ready.")
#     yield
#     print("[shutdown] Cleaning up …")
 
 
# app = FastAPI(title="Sweet Sensations Bakery Voice RAG", lifespan=lifespan)
 
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_methods=["*"],
#     allow_headers=["*"],
# )
 
 
# # ── REST: text query ──────────────────────────────────────────────────────────
# class QueryRequest(BaseModel):
#     query: str
#     voice_response: bool = False  # if True, also return TTS audio
 
 
# class QueryResponse(BaseModel):
#     answer: str
#     audio_base64: str | None = None  # base64-encoded mp3/wav if requested
 
 
# @app.post("/query", response_model=QueryResponse)
# async def query_endpoint(req: QueryRequest):
#     if pipeline is None:
#         raise HTTPException(503, "Pipeline not ready")
 
#     answer = await asyncio.to_thread(pipeline.run, req.query)
 
#     audio_b64 = None
#     if req.voice_response:
#         audio_bytes = await synthesize_speech(answer)
#         audio_b64 = base64.b64encode(audio_bytes).decode()
 
#     return QueryResponse(answer=answer, audio_base64=audio_b64)
 
 
# # ── WebSocket: voice / text streaming ────────────────────────────────────────
# # Protocol (JSON frames):
# #
# # CLIENT → SERVER:
# #   { "type": "text",  "data": "<query string>" }
# #   { "type": "audio", "data": "<base64 raw PCM/WAV bytes>" }
# #
# # SERVER → CLIENT:
# #   { "type": "transcript", "data": "<recognised text>" }   # after STT
# #   { "type": "answer",     "data": "<llm answer text>" }
# #   { "type": "audio",      "data": "<base64 mp3 bytes>" }  # TTS
# #   { "type": "error",      "data": "<message>" }
 
# @app.websocket("/ws")
# async def websocket_endpoint(ws: WebSocket):
#     await ws.accept()
#     print(f"[ws] Client connected: {ws.client}")
 
#     try:
#         while True:
#             raw = await ws.receive_text()
#             try:
#                 frame = json.loads(raw)
#             except json.JSONDecodeError:
#                 await _send(ws, "error", "Invalid JSON frame")
#                 continue
 
#             msg_type = frame.get("type")
#             data = frame.get("data", "")
 
#             # ── Audio input: STT first ──────────────────────────────────────
#             if msg_type == "audio":
#                 audio_bytes = base64.b64decode(data)
#                 query = await asyncio.to_thread(transcribe_audio, audio_bytes)
 
#                 if not query or query.strip() == "":
#                     await _send(ws, "error", "Could not transcribe audio")
#                     continue
 
#                 # Echo transcript back so the client can show it
#                 await _send(ws, "transcript", query)
 
#             # ── Plain text input ────────────────────────────────────────────
#             elif msg_type == "text":
#                 query = data.strip()
#                 if not query:
#                     await _send(ws, "error", "Empty query")
#                     continue
 
#             else:
#                 await _send(ws, "error", f"Unknown frame type: {msg_type}")
#                 continue
 
#             # ── RAG answer ─────────────────────────────────────────────────
#             if pipeline is None:
#                 await _send(ws, "error", "Pipeline not ready")
#                 continue
 
#             answer = await asyncio.to_thread(pipeline.run, query)
#             await _send(ws, "answer", answer)
 
#             # ── TTS response ───────────────────────────────────────────────
#             audio_bytes = await synthesize_speech(answer)
#             audio_b64 = base64.b64encode(audio_bytes).decode()
#             await _send(ws, "audio", audio_b64)
 
#     except WebSocketDisconnect:
#         print(f"[ws] Client disconnected: {ws.client}")
#     except Exception as e:
#         print(f"[ws] Error: {e}")
#         try:
#             await _send(ws, "error", str(e))
#         except Exception:
#             pass
 
 
# async def _send(ws: WebSocket, msg_type: str, data: str):
#     await ws.send_text(json.dumps({"type": msg_type, "data": data}))
 
 
# # ── Health check ─────────────────────────────────────────────────────────────
# @app.get("/health")
# def health():
#     return {"status": "ok", "pipeline_ready": pipeline is not None}


"""
main.py — FastAPI backend for Sweet Sensations Bakery Voice RAG

Endpoints:
  POST /query       — text query, optional TTS response
  WS   /ws          — WebSocket: audio (base64) or text frames
  GET  /health      — health check
"""

import os
import json
import base64
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from index_builder import build_index
from pipeline.rag_pipeline import RAGPipeline
from stt import transcribe_audio
from tts import synthesize_speech

# ── Global pipeline ───────────────────────────────────────────────────────────
pipeline: RAGPipeline | None = None
PDF_PATH = os.getenv("PDF_PATH", "data/Bakery_Chatbot_FAQ.pdf")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    print("[startup] Building RAG index …")
    pipeline = build_index(PDF_PATH)
    print("[startup] RAG pipeline ready.")
    yield
    print("[shutdown] Done.")


app = FastAPI(title="Sweet Sensations Bakery Voice RAG", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── REST: text query ──────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    voice_response: bool = False


class QueryResponse(BaseModel):
    answer: str
    audio_base64: str | None = None


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    if pipeline is None:
        raise HTTPException(503, "Pipeline not ready")

    answer = await asyncio.to_thread(pipeline.run, req.query)

    audio_b64 = None
    if req.voice_response:
        audio_bytes = await synthesize_speech(answer)
        audio_b64 = base64.b64encode(audio_bytes).decode() if audio_bytes else None

    return QueryResponse(answer=answer, audio_base64=audio_b64)


# ── WebSocket ─────────────────────────────────────────────────────────────────
# Frame protocol (JSON):
#   CLIENT → SERVER:
#     { "type": "text",  "data": "<query>" }
#     { "type": "audio", "data": "<base64 wav bytes>" }
#   SERVER → CLIENT:
#     { "type": "transcript", "data": "<text>" }
#     { "type": "answer",     "data": "<text>" }
#     { "type": "audio",      "data": "<base64 mp3>" }
#     { "type": "error",      "data": "<message>" }

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    print(f"[ws] Client connected: {ws.client}")

    try:
        while True:
            raw = await ws.receive_text()
            try:
                frame = json.loads(raw)
            except json.JSONDecodeError:
                await _send(ws, "error", "Invalid JSON frame")
                continue

            msg_type = frame.get("type")
            data     = frame.get("data", "")

            if msg_type == "audio":
                audio_bytes = base64.b64decode(data)
                query = await asyncio.to_thread(transcribe_audio, audio_bytes)
                if not query:
                    await _send(ws, "error", "Could not transcribe audio")
                    continue
                await _send(ws, "transcript", query)

            elif msg_type == "text":
                query = data.strip()
                if not query:
                    await _send(ws, "error", "Empty query")
                    continue
            else:
                await _send(ws, "error", f"Unknown frame type: {msg_type}")
                continue

            if pipeline is None:
                await _send(ws, "error", "Pipeline not ready")
                continue

            answer = await asyncio.to_thread(pipeline.run, query)
            await _send(ws, "answer", answer)

            audio_bytes = await synthesize_speech(answer)
            if audio_bytes:
                await _send(ws, "audio", base64.b64encode(audio_bytes).decode())

    except WebSocketDisconnect:
        print(f"[ws] Client disconnected: {ws.client}")
    except Exception as e:
        print(f"[ws] Error: {e}")
        try:
            await _send(ws, "error", str(e))
        except Exception:
            pass


async def _send(ws: WebSocket, msg_type: str, data: str):
    await ws.send_text(json.dumps({"type": msg_type, "data": data}))


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "pipeline_ready": pipeline is not None}