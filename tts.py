# """
# Text-to-Speech using edge-tts (primary) + gTTS fallback.

# Returns audio as raw bytes (MP3).
# """

# import os
# import io
# import asyncio
# import edge_tts

# # Default voice
# DEFAULT_VOICE = os.getenv("TTS_VOICE", "en-US-JennyNeural")


# # ---------- MAIN ASYNC FUNCTION ----------
# async def synthesize_speech(text: str, voice: str = DEFAULT_VOICE) -> bytes:
#     if not text or not text.strip():
#         return b""

#     try:
#         communicate = edge_tts.Communicate(text, voice)

#         audio_chunks = []
#         async for chunk in communicate.stream():
#             if chunk["type"] == "audio":
#                 audio_chunks.append(chunk["data"])

#         return b"".join(audio_chunks)

#     except Exception as e:
#         print(f"[tts] Edge TTS error: {e}")
#         return await _gtts_fallback(text)


# # ---------- FALLBACK ----------
# async def _gtts_fallback(text: str) -> bytes:
#     try:
#         from gtts import gTTS

#         def _run():
#             tts = gTTS(text=text, lang="en", slow=False)
#             buf = io.BytesIO()
#             tts.write_to_fp(buf)
#             buf.seek(0)
#             return buf.read()

#         return await asyncio.to_thread(_run)

#     except Exception as e:
#         print(f"[tts] gTTS fallback error: {e}")
#         return b""


# # ---------- STREAMLIT SAFE WRAPPER ----------
# def speak(text: str) -> bytes:
#     """
#     Sync wrapper for Streamlit (handles event loop safely)
#     """
#     try:
#         return asyncio.run(synthesize_speech(text))
#     except RuntimeError:
#         # If already inside event loop (rare case)
#         loop = asyncio.get_event_loop()
#         return loop.run_until_complete(synthesize_speech(text))

"""
Text-to-Speech — gTTS (primary, fast) + edge-tts (fallback).

gTTS is simpler and has lower latency overhead in Streamlit.
edge-tts is higher quality but requires async streaming over the network.
Returns MP3 bytes.
"""

import os
import io
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

_TTS_BACKEND = os.getenv("TTS_BACKEND", "gtts")        # "gtts" | "edge"
DEFAULT_VOICE = os.getenv("TTS_VOICE", "en-US-JennyNeural")

# Thread pool for running TTS without blocking Streamlit
_executor = ThreadPoolExecutor(max_workers=2)


# ── gTTS (primary — no streaming, fast round-trip) ──────────────────────────
def _speak_gtts(text: str, lang: str = "en") -> bytes:
    try:
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text=text, lang=lang, slow=False).write_to_fp(buf)
        buf.seek(0)
        return buf.read()
    except Exception as e:
        print(f"[tts] gTTS error: {e}")
        return b""


# ── edge-tts (fallback / high quality) ──────────────────────────────────────
def _speak_edge_sync(text: str, voice: str = DEFAULT_VOICE) -> bytes:
    """Run edge-tts in a fresh event loop (safe outside async context)."""
    async def _inner():
        try:
            import edge_tts
            communicate = edge_tts.Communicate(text, voice)
            chunks = []
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    chunks.append(chunk["data"])
            return b"".join(chunks)
        except Exception as e:
            print(f"[tts] edge-tts error: {e}")
            return b""

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(_inner())
    finally:
        loop.close()


# ── Async wrapper (used by FastAPI / WebSocket backend) ─────────────────────
async def synthesize_speech(text: str, voice: str = DEFAULT_VOICE) -> bytes:
    """Async-safe TTS — runs blocking I/O in a thread pool."""
    if not text or not text.strip():
        return b""

    if _TTS_BACKEND == "edge":
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_executor, _speak_edge_sync, text, voice)
    else:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_executor, _speak_gtts, text)


# ── Streamlit sync wrapper ───────────────────────────────────────────────────
def speak(text: str) -> bytes:
    """
    Sync wrapper safe for Streamlit.
    Runs TTS in a background thread so it never conflicts with
    Streamlit's internal asyncio event loop.
    """
    if not text or not text.strip():
        return b""

    result_container = {}
    error_container = {}

    def _run():
        try:
            if _TTS_BACKEND == "edge":
                result_container["audio"] = _speak_edge_sync(text)
            else:
                result_container["audio"] = _speak_gtts(text)
        except Exception as e:
            error_container["err"] = e
            result_container["audio"] = b""

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=20)   # hard cap — never block Streamlit more than 20s

    if error_container:
        print(f"[tts] speak() error: {error_container['err']}")

    return result_container.get("audio", b"")