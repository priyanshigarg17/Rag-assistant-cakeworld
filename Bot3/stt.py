"""
Speech-to-Text using OpenAI Whisper (runs locally, no API key needed).

Accepts raw audio bytes (WAV, MP3, WebM, OGG, etc.) and returns the
transcribed text string.

Install:  pip install openai-whisper
          pip install ffmpeg-python   # needs ffmpeg binary too
          apt-get install ffmpeg      # on Debian/Ubuntu
"""

import io
import tempfile
import os
import whisper

# Load once at module import (lazy-load on first call if you prefer)
# "base" is a good balance of speed vs accuracy; use "small" or "medium"
# for better accuracy at the cost of more VRAM / CPU time.
_WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "base")
_model = None


def _get_model():
    global _model
    if _model is None:
        print(f"[stt] Loading Whisper model '{_WHISPER_MODEL_NAME}' …")
        _model = whisper.load_model(_WHISPER_MODEL_NAME)
        print("[stt] Whisper model loaded.")
    return _model


def transcribe_audio(audio_bytes: bytes, language: str = "en") -> str:
    """
    Transcribe raw audio bytes → text string.

    Parameters
    ----------
    audio_bytes : bytes
        Raw audio in any format Whisper / ffmpeg can decode
        (WAV, MP3, WebM, OGG, FLAC, …).
    language : str
        ISO-639-1 language hint. Pass None to auto-detect.

    Returns
    -------
    str
        Transcribed text, or empty string on failure.
    """
    if not audio_bytes:
        return ""

    model = _get_model()

    # Write to a named temp file because Whisper needs a file path
    suffix = ".wav"  # default; whisper/ffmpeg will handle other formats too
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        options = {}
        if language:
            options["language"] = language

        result = model.transcribe(tmp_path, **options)
        text = result.get("text", "").strip()
        return text
    except Exception as e:
        print(f"[stt] Transcription error: {e}")
        return ""
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass