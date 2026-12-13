"""
Client minimal de l'API Groq (compatible OpenAI).

httpx suffit : pas de SDK à installer, et chaque erreur garde le
code HTTP et le délai `retry-after` dont la bascule de modèle a
besoin.
"""

from __future__ import annotations

from typing import Any

import httpx


API_URL = "https://api.groq.com/openai/v1"


class GroqError(RuntimeError):
    """Erreur de l'API Groq ; `status_code` vaut None hors réponse HTTP."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


def _retry_after(response: httpx.Response) -> float | None:
    try:
        return float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return None


class GroqClient:
    def __init__(self, api_key: str, timeout: float = 60.0) -> None:
        self._http = httpx.Client(
            base_url=API_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )

    def _post(self, path: str, **request: Any) -> dict[str, Any]:
        try:
            response = self._http.post(path, **request)
        except httpx.TimeoutException as error:
            raise GroqError(f"Timeout Groq : {error}") from error
        except httpx.HTTPError as error:
            raise GroqError(f"Groq injoignable : {error}") from error

        if response.status_code >= 400:
            raise GroqError(
                f"Groq {response.status_code} : {response.text[:300]}",
                status_code=response.status_code,
                retry_after=_retry_after(response),
            )

        return response.json()

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Retourne le premier choix : `message` et `finish_reason`."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            # Compte aussi le raisonnement des modèles gpt-oss.
            "max_completion_tokens": max_tokens,
        }

        if "gpt-oss" in model:
            payload["reasoning_effort"] = "low"

        if tools:
            payload["tools"] = tools

        return self._post("/chat/completions", json=payload)["choices"][0]

    def transcribe(
        self,
        data: bytes,
        filename: str,
        mime_type: str,
        model: str,
    ) -> dict[str, Any]:
        """Transcription Whisper, découpée en segments (`verbose_json`)."""
        return self._post(
            "/audio/transcriptions",
            files={"file": (filename, data, mime_type)},
            data={
                "model": model,
                "temperature": "0",
                "response_format": "verbose_json",
            },
        )
