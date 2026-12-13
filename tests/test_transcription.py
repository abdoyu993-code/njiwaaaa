from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.ai import transcription
from backend.app.main import app
from backend.app.routes import ask as ask_module


client = TestClient(app)
AUDIO = b"\x1aE\xdf\xa3" + b"\x00" * 2000


def post(data: bytes = AUDIO, content_type: str = "audio/webm;codecs=opus"):
    return client.post(
        "/ask/transcribe",
        files={"audio": ("message.webm", data, content_type)},
    )


def test_transcribe_returns_text(monkeypatch):
    seen = {}

    def fake(data, mime_type):
        seen["mime"] = mime_type
        seen["size"] = len(data)
        return "كيفاش ندير الدوبليكاطا ديال البيرمي؟"

    monkeypatch.setattr(ask_module, "transcribe_audio", fake)

    response = post()

    assert response.status_code == 200
    assert response.json() == {"text": "كيفاش ندير الدوبليكاطا ديال البيرمي؟"}
    assert seen == {"mime": "audio/webm", "size": len(AUDIO)}


def test_transcribe_rejects_non_audio(monkeypatch):
    monkeypatch.setattr(ask_module, "transcribe_audio", lambda **_: "x")

    assert post(content_type="application/pdf").status_code == 415


def test_transcribe_rejects_too_large(monkeypatch):
    monkeypatch.setattr(ask_module, "transcribe_audio", lambda **_: "x")

    response = post(data=b"\x00" * (transcription.MAX_AUDIO_BYTES + 1))

    assert response.status_code == 413


def test_transcribe_rejects_empty(monkeypatch):
    monkeypatch.setattr(ask_module, "transcribe_audio", lambda **_: "x")

    assert post(data=b"\x00" * 10).status_code == 400


def test_transcribe_reports_unavailable(monkeypatch):
    def unavailable(**_):
        raise transcription.TranscriptionUnavailable("indisponible")

    monkeypatch.setattr(ask_module, "transcribe_audio", unavailable)

    response = post()

    assert response.status_code == 503
    assert response.json()["detail"] == "indisponible"


def test_spoken_text_drops_silent_segments():
    # Sur un silence, Whisper invente une phrase : son segment est écarté.
    result = {
        "text": "Bonjour. Sous-titres réalisés par la communauté.",
        "segments": [
            {"text": " Bonjour.", "no_speech_prob": 0.05},
            {"text": " Sous-titres réalisés par la communauté.", "no_speech_prob": 0.92},
        ],
    }

    assert transcription.spoken_text(result) == "Bonjour."
    assert transcription.spoken_text({"text": " Salam ", "segments": None}) == "Salam"
