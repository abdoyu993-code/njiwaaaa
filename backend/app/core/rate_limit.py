from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Callable

from fastapi import HTTPException, Request

from backend.app.core.config import settings


class SlidingWindowLimiter:
    """
    Limiteur en mémoire à fenêtre glissante, par adresse IP.

    Suffisant pour une instance unique d'uvicorn. Derrière
    plusieurs processus, il faudra un stockage partagé (Redis).
    """

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(
        self,
        key: str,
        max_requests: int,
        window_seconds: float,
    ) -> float | None:
        """Enregistre un appel ; retourne le délai d'attente si refusé."""
        now = time.monotonic()

        with self._lock:
            hits = self._hits[key]

            while hits and hits[0] <= now - window_seconds:
                hits.popleft()

            if len(hits) >= max_requests:
                return max(
                    hits[0] + window_seconds - now,
                    1.0,
                )

            hits.append(now)

            return None

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = SlidingWindowLimiter()


def rate_limit(
    bucket: str,
    max_requests: int,
    window_seconds: float,
) -> Callable[[Request], None]:
    """Dépendance FastAPI limitant un groupe de routes par IP."""

    def dependency(request: Request) -> None:
        if not settings.rate_limit_enabled:
            return

        # request.client.host et non X-Forwarded-For, qui est
        # falsifiable par le client.
        client = request.client.host if request.client else "inconnu"

        retry_after = limiter.hit(
            key=f"{bucket}:{client}",
            max_requests=max_requests,
            window_seconds=window_seconds,
        )

        if retry_after is not None:
            raise HTTPException(
                status_code=429,
                detail=(
                    "Trop de requêtes. Merci de réessayer "
                    f"dans {int(retry_after)} secondes."
                ),
                headers={"Retry-After": str(int(retry_after))},
            )

    return dependency
