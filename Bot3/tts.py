"""
Text-to-Speech using edge-tts (Microsoft Edge neural voices — free, no key).

Returns audio as raw bytes (MP3).

Install:  pip install edge-tts

Available voices: run `edge-tts --list-voices` in terminal.
Default: en-US-JennyNeural (warm, clear, female US English).
"""

import os
import io
import asyncio
import tempfile
import edge_tts

# Change this to any voice from `edge-tts --list-voices`
DEFAULT_VOICE = os.getenv("TTS_VOICE", "en-US-JennyNeural")


async def synthesize_speech(text: str, voice: str = DEFAULT_VOICE) -> bytes:
    """
    Convert text → MP3 audio bytes using Edge TTS.

    Parameters
    ----------
    text  : str   The text to speak.
    voice : str   Edge TTS voice name.

    Returns
    -------
    bytes   Raw MP3 audio data, or empty bytes on failure.
    """
    if not text or not text.strip():
        return b""

    try:
        communicate = edge_tts.Communicate(text, voice)

        # Collect all audio chunks
        audio_chunks = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_chunks.append(chunk["data"])

        return b"".join(audio_chunks)

    except Exception as e:
        print(f"[tts] Edge TTS error: {e}")
        # Fallback to gTTS if edge-tts fails (requires internet)
        return await _gtts_fallback(text)


async def _gtts_fallback(text: str) -> bytes:
    """Fallback: Google TTS via gTTS library. Install: pip install gTTS"""
    try:
        from gtts import gTTS

        def _run():
            tts = gTTS(text=text, lang="en", slow=False)
            buf = io.BytesIO()
            tts.write_to_fp(buf)
            buf.seek(0)
            return buf.read()

        return await asyncio.to_thread(_run)
    except Exception as e:
        print(f"[tts] gTTS fallback error: {e}")
        return b""