from __future__ import annotations

import io
import wave

import pytest
from fastapi.testclient import TestClient

from backend.app.ai import speech
from backend.app.main import app
from backend.app.routes import ask as ask_module


client = TestClient(app)


def test_speech_returns_wav(monkeypatch):
    seen = {}

    def fake(text, language):
        seen.update(text=text, language=language)
        return b"RIFF-audio"

    monkeypatch.setattr(ask_module, "synthesize", fake)

    response = client.post("/ask/speech", json={"text": "مرحبا", "language": "ar"})

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content == b"RIFF-audio"
    assert seen == {"text": "مرحبا", "language": "ar"}


def test_speech_rejects_unknown_language_and_long_text(monkeypatch):
    monkeypatch.setattr(ask_module, "synthesize", lambda text, language: b"x")

    assert client.post("/ask/speech", json={"text": "Hello", "language": "en"}).status_code == 422
    too_long = "a" * (speech.MAX_SPEECH_CHARS + 1)
    assert client.post("/ask/speech", json={"text": too_long}).status_code == 422


def test_speech_reports_missing_voice(monkeypatch, tmp_path):
    monkeypatch.setattr(speech, "VOICES_DIR", tmp_path)
    speech._voice.cache_clear()

    response = client.post("/ask/speech", json={"text": "Bonjour."})

    assert response.status_code == 503
    speech._voice.cache_clear()


@pytest.mark.skipif(
    not (speech.VOICES_DIR / f"{speech.VOICES['fr']}.onnx").exists(),
    reason="voix Piper non téléchargée",
)
def test_piper_reads_french():
    audio = speech.synthesize("Bonjour.", "fr")

    with wave.open(io.BytesIO(audio)) as wav_file:
        assert wav_file.getnframes() > 0
