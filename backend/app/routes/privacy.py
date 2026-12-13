"""
Données personnelles : ce que le citoyen doit savoir (durées de
conservation, contact) et l'effacement de ses conversations.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.analytics.service import delete_session_conversations
from backend.app.core.config import settings
from backend.app.core.rate_limit import rate_limit
from backend.app.database.session import get_session


router = APIRouter(
    prefix="/privacy",
    tags=["Données personnelles"],
)


@router.get("")
def privacy_policy() -> dict[str, object]:
    """Durées réellement appliquées par la purge automatique."""
    return {
        "conversation_retention_days": settings.conversation_retention_days,
        "complaint_retention_days": settings.complaint_retention_days,
        "contact": settings.privacy_contact,
    }


@router.delete(
    "/conversations",
    dependencies=[Depends(rate_limit("privacy", 10, 60))],
)
def erase_conversations(
    session_id: str = Query(..., min_length=8, max_length=64),
    session: Session = Depends(get_session),
) -> dict[str, int]:
    """Droit à l'effacement : supprime les échanges de cette session."""
    return {
        "deleted": delete_session_conversations(
            session=session,
            session_id=session_id,
        )
    }
