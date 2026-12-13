"""
Lecture à voix haute des réponses avec Piper, sur le serveur.

Les voix sont calculées localement : le texte ne quitte pas le
serveur, et la voix est la même quel que soit l'appareil du citoyen.

Installation des voix (environ 60 Mo chacune) :
python -m piper_tts.download_voices fr_FR-siwis-medium ar_JO-kareem-medium --download-dir backend/models/voices
"""

from __future__ import annotations

import io
import wave
from functools import lru_cache
from typing import Any

from backend.app.core.config import PROJECT_ROOT


VOICES_DIR = PROJECT_ROOT / "backend" / "models" / "voices"

# Voix les mieux comprises par Whisper lors des essais.
VOICES = {
    "fr": "fr_FR-siwis-medium",
    "ar": "ar_JO-kareem-medium",
}

# Un appel = un groupe de phrases (moins d'une seconde de calcul) :
# l'interface découpe la réponse pour commencer à lire plus tôt.
MAX_SPEECH_CHARS = 1000


class SpeechUnavailable(RuntimeError):
    """Piper ou la voix demandée n'est pas installé."""


@lru_cache(maxsize=None)
def _voice(name: str) -> Any:
    path = VOICES_DIR / f"{name}.onnx"

    try:
        from piper_tts import PiperVoice
    except ImportError as error:
        raise SpeechUnavailable(
            "La lecture à voix haute n'est pas installée sur le serveur."
        ) from error

    if not path.exists():
        raise SpeechUnavailable(
            "La lecture à voix haute n'est pas installée sur le serveur."
        )

    return PiperVoice.load(path)


def synthesize(text: str, language: str) -> bytes:
    """Retourne le texte lu à voix haute, au format WAV."""
    voice = _voice(VOICES[language])
    # shortcut: WAV non compressé (environ 45 Ko par seconde, 2 Mo pour
    # une longue réponse), passer en Opus si l'écoute se fait surtout
    # en données mobiles.
    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)

    return buffer.getvalue()
