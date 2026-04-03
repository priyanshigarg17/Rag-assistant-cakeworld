# """
# Speech-to-Text using OpenAI Whisper (local, no API key needed)
# """

# import os
# import tempfile
# import whisper

# # Model config
# _WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "base")
# _model = None


# # ---------- LOAD MODEL (ONCE) ----------
# def _get_model():
#     global _model
#     if _model is None:
#         print(f"[stt] Loading Whisper model: {_WHISPER_MODEL_NAME}")
#         _model = whisper.load_model(_WHISPER_MODEL_NAME)
#         print("[stt] Model loaded successfully")
#     return _model


# # ---------- TRANSCRIBE ----------
# def transcribe_audio(audio_bytes: bytes, language: str = "en") -> str:
#     if not audio_bytes:
#         return ""

#     try:
#         model = _get_model()

#         # Save audio temporarily
#         with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
#             tmp.write(audio_bytes)
#             tmp_path = tmp.name

#         # Transcribe
#         result = model.transcribe(
#             tmp_path,
#             language=language if language else None,
#             fp16=False  # IMPORTANT for Windows / CPU
#         )

#         text = result.get("text", "").strip()
#         return text

#     except Exception as e:
#         print(f"[stt] Error: {e}")
#         return ""

#     finally:
#         # Clean temp file
#         try:
#             os.remove(tmp_path)
#         except Exception:
#             pass

"""
Speech-to-Text — Groq Whisper API (primary, ~1-2s) + local Whisper tiny (fallback).

Groq's hosted Whisper is dramatically faster than running locally.
Set GROQ_API_KEY in your .env to enable the fast path.
"""

import os
import io
import tempfile
import threading
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# ── Lazy-load local model only if Groq is unavailable ───────────────────────
_local_model = None
_model_lock = threading.Lock()


def _get_local_model():
    """Load tiny Whisper model once (fastest local option)."""
    global _local_model
    with _model_lock:
        if _local_model is None:
            import whisper
            model_name = os.getenv("WHISPER_MODEL", "tiny")   # tiny = ~1-3s vs base = 30-40s
            print(f"[stt] Loading local Whisper model: {model_name}")
            _local_model = whisper.load_model(model_name)
            print("[stt] Local model ready.")
    return _local_model


# ── Primary: Groq Whisper (fastest, ~1-2s) ──────────────────────────────────
def _transcribe_groq(audio_bytes: bytes) -> str:
    """Use Groq-hosted whisper-large-v3 for near-instant transcription."""
    try:
        from groq import Groq
        client = Groq(api_key=GROQ_API_KEY)

        # Write to a named temp file — Groq SDK needs a real file object
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            with open(tmp_path, "rb") as f:
                transcription = client.audio.transcriptions.create(
                    file=("audio.wav", f, "audio/wav"),
                    model="whisper-large-v3-turbo",   # fastest Groq Whisper variant
                    language="en",
                    response_format="text",
                )
            return (transcription or "").strip()
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    except Exception as e:
        print(f"[stt] Groq Whisper error: {e}")
        raise


# ── Fallback: local Whisper tiny ────────────────────────────────────────────
def _transcribe_local(audio_bytes: bytes, language: str = "en") -> str:
    try:
        model = _get_local_model()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            result = model.transcribe(
                tmp_path,
                language=language or None,
                fp16=False,
            )
            return result.get("text", "").strip()
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    except Exception as e:
        print(f"[stt] Local Whisper error: {e}")
        return ""


# ── Public API ───────────────────────────────────────────────────────────────
def transcribe_audio(audio_bytes: bytes, language: str = "en") -> str:
    """
    Transcribe audio bytes to text.
    Uses Groq Whisper if GROQ_API_KEY is set, else falls back to local tiny model.
    """
    if not audio_bytes:
        return ""

    if GROQ_API_KEY:
        try:
            text = _transcribe_groq(audio_bytes)
            if text:
                return text
            print("[stt] Groq returned empty — falling back to local model.")
        except Exception:
            print("[stt] Falling back to local Whisper model.")

    return _transcribe_local(audio_bytes, language)