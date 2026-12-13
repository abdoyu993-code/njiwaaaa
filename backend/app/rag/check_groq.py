"""Vérifie la clé Groq : python -m backend.app.rag.check_groq"""

from __future__ import annotations

from backend.app.ai.groq_client import GroqClient, GroqError
from backend.app.core.config import settings


if not settings.groq_api_key:
    raise SystemExit("GROQ_API_KEY est absente du fichier .env")

print(f"Modèle utilisé : {settings.groq_model}")

try:
    choice = GroqClient(settings.groq_api_key).chat(
        model=settings.groq_model,
        messages=[
            {
                "role": "user",
                "content": (
                    "La NARSA est l'Agence nationale de la sécurité "
                    "routière du Maroc. Réponds en français en une "
                    "seule phrase : quel est son rôle principal ?"
                ),
            }
        ],
    )
except GroqError as error:
    if error.status_code == 401:
        # Une variable d'environnement système passe avant le .env.
        raise SystemExit(
            "Clé refusée par Groq. Vérifiez GROQ_API_KEY dans .env et "
            "qu'aucune variable d'environnement Windows du même nom "
            f"ne la remplace (clé lue : {settings.groq_api_key[:6]}…)."
        ) from error
    raise

print("\nRéponse Groq :")
print(choice["message"]["content"])
