from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from backend.app.ai.sentiment import analyze_sentiment
from backend.app.analytics import service as analytics
from backend.app.database import backup
from backend.app.database.models import ConversationLog
from backend.app.database.session import SessionLocal
from backend.app.main import app
from backend.app.routes import ask as ask_route
from tests.test_feedback import fake_answer


client = TestClient(app)


@pytest.fixture(autouse=True)
def fake_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ask_route,
        "generate_answer",
        lambda **kwargs: fake_answer(kwargs["question"]),
    )


def ask(question: str, consent: bool, session_id: str = "privacy-test") -> dict:
    return client.post(
        "/ask",
        json={"question": question, "session_id": session_id, "consent": consent},
    ).json()


def stored(interaction_id: int) -> ConversationLog:
    with SessionLocal() as session:
        return session.get(ConversationLog, interaction_id)


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("C'est inadmissible, personne ne répond !!", "negatif"),
        ("حشومة هادشي، عييت ما نتسنى", "negatif"),
        ("7chouma had lmochkil dyal lpermis", "negatif"),
        ("J'ai perdu mon permis, que faire ?", "neutre"),
        ("Merci, c'est parfait", "positif"),
    ],
)
def test_sentiment_lexicon(text: str, label: str) -> None:
    assert analyze_sentiment(text)["label"] == label


def test_frustrated_citizen_gets_empathy_and_is_logged() -> None:
    payload = ask("C'est inadmissible, toujours pas de duplicata de permis", True)

    assert payload["metadata"]["sentiment"]["label"] == "negatif"
    assert payload["answer"].startswith("Je comprends votre agacement")
    assert stored(payload["metadata"]["interaction_id"]).sentiment == "negatif"


def test_dashboard_shows_sentiment() -> None:
    from tests.test_admin import admin_headers

    question = "C'est scandaleux, personne ne répond pour ma carte grise"
    ask(question, True)
    ask(question, True)
    ask("C'est scandaleux, toujours rien pour mon permis", False)

    data = client.get("/admin/dashboard?days=7", headers=admin_headers()).json()
    unhappy = [item["question"] for item in data["unhappy"]]

    assert data["sentiment"]["negatif"] >= 2
    assert set(data["sentiment_previous"]) == {"negatif", "neutre", "positif"}
    assert data["timeseries"][-1]["unhappy"] >= 2
    assert unhappy.count(question) == 1 and analytics.NOT_KEPT not in unhappy
    assert data["recent"][0]["sentiment"] == "negatif"


def test_without_consent_text_and_session_are_not_kept() -> None:
    payload = ask("Duplicata du permis de conduire perdu", False)
    entry = stored(payload["metadata"]["interaction_id"])

    assert entry.question == analytics.NOT_KEPT
    assert entry.answer == analytics.NOT_KEPT
    assert entry.session_id is None
    assert entry.domain == "permis"


def test_citizen_can_erase_conversations() -> None:
    payload = ask("Duplicata du permis de conduire perdu", True, "session-a-effacer")

    response = client.delete(
        "/privacy/conversations", params={"session_id": "session-a-effacer"}
    )

    assert response.json()["deleted"] >= 1
    assert stored(payload["metadata"]["interaction_id"]) is None


def test_privacy_question_is_answered_with_real_durations() -> None:
    policy = client.get("/privacy").json()
    payload = ask("Que faites-vous de mes données personnelles ?", True)

    assert payload["intent"] == "donnees_personnelles"
    assert f"{policy['conversation_retention_days']} jours" in payload["answer"]
    assert policy["contact"] in payload["answer"]


def test_purge_removes_expired_conversations() -> None:
    old = datetime.now(timezone.utc) - timedelta(days=4000)

    with SessionLocal() as session:
        entry = ConversationLog(
            question="ancienne", answer="ancienne", domain="permis",
            intent="x", confidence=1.0, status="context_found",
            created_at=old,
        )
        session.add(entry)
        session.commit()
        entry_id = entry.id

        removed = analytics.purge_expired_data(session, force=True)

    assert removed["conversations"] >= 1
    assert stored(entry_id) is None


def test_complaint_requires_consent() -> None:
    response = client.post(
        "/complaints",
        json={
            "full_name": "Youssef El Amrani",
            "email": "youssef@example.ma",
            "category": "permis",
            "subject": "Retard de duplicata",
            "message": "Ma demande est sans réponse depuis deux mois.",
            "consent": False,
        },
    )

    assert response.status_code == 422


def test_backup_then_restore_brings_data_back(tmp_path) -> None:
    database = tmp_path / "narsa.db"
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "permis.md").write_text("version 1", encoding="utf-8")
    folders = {"documents": documents}
    backups = tmp_path / "backups"

    with closing(sqlite3.connect(database)) as connection:
        connection.execute("CREATE TABLE complaints (reference TEXT)")
        connection.execute("INSERT INTO complaints VALUES ('NARSA-2026-ABC123')")
        connection.commit()

    archive = backup.create_backup(database, folders, backups, keep=5)

    # Incident : données perdues, document altéré.
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("DELETE FROM complaints")
        connection.commit()
    (documents / "permis.md").write_text("version 2", encoding="utf-8")
    (documents / "intrus.md").write_text("x", encoding="utf-8")

    safety = backup.restore_backup(archive, database, folders, backups)

    with closing(sqlite3.connect(database)) as connection:
        rows = connection.execute("SELECT reference FROM complaints").fetchall()

    assert rows == [("NARSA-2026-ABC123",)]
    assert (documents / "permis.md").read_text(encoding="utf-8") == "version 1"
    assert not (documents / "intrus.md").exists()
    assert safety.exists() and safety != archive


def test_backup_rotation_keeps_latest(tmp_path) -> None:
    database = tmp_path / "narsa.db"
    sqlite3.connect(database).close()

    for _ in range(3):
        backup.create_backup(database, {}, tmp_path / "backups", keep=2)

    assert len(backup.list_backups(tmp_path / "backups")) == 2
