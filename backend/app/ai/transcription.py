"""
Transcription des messages vocaux du citoyen avec Whisper (Groq).

Whisper reconnaît le français et l'arabe, darija comprise, là où la
reconnaissance vocale des navigateurs gère mal la darija.
"""

from __future__ import annotations

from typing import Any

from backend.app.core.config import settings
from backend.app.rag.generation_service import get_generation_service


# Environ 3 minutes d'audio compressé (Opus/WebM) : au-delà, le
# message est refusé avant tout appel à Groq.
MAX_AUDIO_BYTES = 4 * 1024 * 1024

# Formats lus par Groq ; l'extension du fichier lui indique le format.
EXTENSIONS = {
    "audio/webm": "webm",
    "audio/ogg": "ogg",
    "audio/mp4": "mp4",
    "audio/mpeg": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
}
ALLOWED_AUDIO_TYPES = set(EXTENSIONS)

# Sur un silence, Whisper invente une phrase type (« Sous-titres
# réalisés par… ») : ces segments-là sont écartés.
NO_SPEECH_THRESHOLD = 0.6


class TranscriptionUnavailable(RuntimeError):
    """Groq n'est pas configuré ou ne répond pas."""


def base_mime_type(content_type: str | None) -> str:
    # « audio/webm;codecs=opus » → « audio/webm »
    return (content_type or "").split(";")[0].strip().lower()


def spoken_text(result: dict[str, Any]) -> str:
    """Texte des seuls segments où Whisper entend une voix."""
    segments = result.get("segments")

    if segments is None:
        return (result.get("text") or "").strip()

    return " ".join(
        (segment.get("text") or "").strip()
        for segment in segments
        if segment.get("no_speech_prob", 0.0) < NO_SPEECH_THRESHOLD
    ).strip()


def transcribe_audio(data: bytes, mime_type: str) -> str:
    """Retourne le texte prononcé (chaîne vide si rien d'audible)."""
    service = get_generation_service()

    if service.client is None:
        raise TranscriptionUnavailable(
            "La transcription vocale est momentanément indisponible."
        )

    try:
        result = service.client.transcribe(
            data=data,
            filename=f"message.{EXTENSIONS.get(mime_type, 'webm')}",
            mime_type=mime_type,
            model=settings.groq_transcription_model,
        )
    except Exception as error:
        print(
            "Transcription Groq impossible :",
            f"{type(error).__name__}: {error}",
        )
        raise TranscriptionUnavailable(
            "La transcription vocale est momentanément indisponible."
        ) from error

    return spoken_text(result)
