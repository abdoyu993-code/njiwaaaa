from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[3]

load_dotenv(PROJECT_ROOT / ".env")


def _get_bool(
    name: str,
    default: bool = False,
) -> bool:
    raw = os.getenv(name)

    if raw is None:
        return default

    return raw.strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
        "oui",
    }


def _get_int(
    name: str,
    default: int,
) -> int:
    raw = os.getenv(name)

    if raw is None or not raw.strip():
        return default

    try:
        return int(raw.strip())
    except ValueError:
        return default


WEAK_ADMIN_PASSWORDS = {
    "narsa2026",
    "admin",
    "password",
}

WEAK_ADMIN_SECRETS = {
    "narsa-secret-local",
    "changez-cette-valeur-en-production",
    "secret-de-test",
}


class Settings:
    """Configuration applicative lue depuis l'environnement."""

    def __init__(self) -> None:
        self.project_root = PROJECT_ROOT

        # --- API ---
        self.app_name = "NARSA AI Assistant API"
        self.app_version = "2.0.0"
        self.cors_origins = [
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS",
                # L'interface est servie par l'API elle-même :
                # aucune autre origine n'est nécessaire par défaut.
                "http://127.0.0.1:8000,http://localhost:8000",
            ).split(",")
            if origin.strip()
        ]

        # --- Groq (génération et transcription) ---
        self.groq_api_key = (
            os.getenv("GROQ_API_KEY") or ""
        ).strip()
        self.groq_model = (
            os.getenv("GROQ_MODEL")
            or "openai/gpt-oss-120b"
        ).strip()

        # Modèles de repli essayés quand la limite du modèle
        # principal est atteinte (chaque modèle a sa propre limite).
        self.groq_fallback_models = [
            model.strip()
            for model in (
                os.getenv("GROQ_FALLBACK_MODELS")
                or "openai/gpt-oss-20b"
            ).split(",")
            if model.strip()
        ]
        self.groq_transcription_model = (
            os.getenv("GROQ_TRANSCRIPTION_MODEL")
            or "whisper-large-v3"
        ).strip()

        # Repos d'un modèle après un 429, quand Groq n'annonce pas
        # lui-même le délai (en-tête retry-after).
        self.quota_cooldown_seconds = float(
            _get_int("QUOTA_COOLDOWN_SECONDS", 60)
        )

        # --- Base de données ---
        self.database_url = (
            os.getenv("DATABASE_URL")
            or f"sqlite:///{PROJECT_ROOT / 'backend' / 'data' / 'narsa.db'}"
        ).strip()

        # --- Espace administration ---
        self.admin_username = (
            os.getenv("ADMIN_USERNAME") or "agent"
        ).strip()
        self.admin_password = (
            os.getenv("ADMIN_PASSWORD") or "narsa2026"
        ).strip()
        self.admin_display_name = (
            os.getenv("ADMIN_DISPLAY_NAME")
            or "Agent NARSA"
        ).strip()
        self.admin_token_ttl_minutes = _get_int(
            "ADMIN_TOKEN_TTL_MINUTES",
            480,
        )
        self.admin_secret = (
            os.getenv("ADMIN_SECRET")
            or "narsa-secret-local"
        ).strip()

        # Autorise les identifiants de démonstration (tests et
        # poste de développement uniquement).
        self.allow_insecure_defaults = _get_bool(
            "ALLOW_INSECURE_DEFAULTS",
            False,
        )

        # --- Limitation de débit ---
        self.rate_limit_enabled = _get_bool(
            "RATE_LIMIT_ENABLED",
            True,
        )

        # --- Démarrage ---
        # Précharge les modèles au lancement pour éviter
        # une première question très lente.
        self.preload_models = _get_bool(
            "PRELOAD_MODELS",
            True,
        )

        # --- Notifications email ---
        self.email_enabled = _get_bool(
            "EMAIL_ENABLED",
            True,
        )
        self.smtp_host = (
            os.getenv("SMTP_HOST") or ""
        ).strip()
        self.smtp_port = _get_int("SMTP_PORT", 587)
        self.smtp_username = (
            os.getenv("SMTP_USERNAME") or ""
        ).strip()
        self.smtp_password = os.getenv("SMTP_PASSWORD") or ""
        self.smtp_use_tls = _get_bool("SMTP_USE_TLS", True)
        self.smtp_use_ssl = _get_bool("SMTP_USE_SSL", False)
        self.smtp_timeout = float(
            _get_int("SMTP_TIMEOUT", 10)
        )
        self.email_sender = (
            os.getenv("EMAIL_SENDER")
            or "no-reply@narsa.gov.ma"
        ).strip()
        self.portal_url = (
            os.getenv("PORTAL_URL")
            or "http://127.0.0.1:8000"
        ).strip().rstrip("/")

        # --- Cache des réponses ---
        self.answer_cache_enabled = _get_bool(
            "ANSWER_CACHE_ENABLED",
            True,
        )

        # --- RAG agentique ---
        # Le modèle mène lui-même ses recherches documentaires
        # (outil appelé en boucle) avant de répondre.
        self.agentic_rag = _get_bool(
            "AGENTIC_RAG",
            True,
        )
        self.agent_max_steps = max(
            1,
            _get_int("AGENT_MAX_STEPS", 4),
        )

        # --- Journalisation des conversations ---
        self.log_conversations = _get_bool(
            "LOG_CONVERSATIONS",
            True,
        )

        # --- Données personnelles (loi 09-08) ---
        # Durées annoncées au citoyen et appliquées par la purge
        # automatique ; 0 désactive la purge.
        self.conversation_retention_days = max(
            0,
            _get_int("CONVERSATION_RETENTION_DAYS", 365),
        )
        self.complaint_retention_days = max(
            0,
            _get_int("COMPLAINT_RETENTION_DAYS", 730),
        )
        self.privacy_contact = (
            os.getenv("PRIVACY_CONTACT") or "contact@narsa.gov.ma"
        ).strip()

        # --- Sauvegardes ---
        self.backup_dir = PROJECT_ROOT / (
            os.getenv("BACKUP_DIR") or "backups"
        )
        self.backup_keep = max(1, _get_int("BACKUP_KEEP", 14))

        # --- Frontend statique ---
        self.serve_frontend = _get_bool(
            "SERVE_FRONTEND",
            True,
        )
        self.frontend_dir = (
            PROJECT_ROOT / "frontend" / "web"
        )

    @property
    def generation_enabled(self) -> bool:
        return bool(self.groq_api_key)

    def insecure_admin_settings(self) -> list[str]:
        """Liste les réglages d'administration trop faibles."""
        problems: list[str] = []

        if self.admin_password in WEAK_ADMIN_PASSWORDS:
            problems.append(
                "ADMIN_PASSWORD utilise la valeur par défaut publique"
            )
        elif len(self.admin_password) < 12:
            problems.append(
                "ADMIN_PASSWORD doit faire au moins 12 caractères"
            )

        if self.admin_secret in WEAK_ADMIN_SECRETS:
            problems.append(
                "ADMIN_SECRET utilise la valeur par défaut publique"
            )
        elif len(self.admin_secret) < 32:
            problems.append(
                "ADMIN_SECRET doit faire au moins 32 caractères"
            )

        return problems

    def check_security(self) -> None:
        """
        Refuse de démarrer avec des secrets d'administration
        publics : n'importe qui pourrait se connecter ou
        forger un jeton agent.
        """
        problems = self.insecure_admin_settings()

        if not problems:
            return

        message = (
            "Configuration d'administration non sûre : "
            + " ; ".join(problems)
            + ". Renseignez des valeurs fortes dans .env, par "
            "exemple ADMIN_SECRET=$(python -c \"import secrets;"
            "print(secrets.token_urlsafe(48))\"), ou mettez "
            "ALLOW_INSECURE_DEFAULTS=true en développement."
        )

        if self.allow_insecure_defaults:
            logging.getLogger("narsa").warning(message)
            return

        raise RuntimeError(message)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
