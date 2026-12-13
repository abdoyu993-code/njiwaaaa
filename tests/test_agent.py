from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from backend.app.ai.groq_client import GroqError
from backend.app.core.config import settings
from backend.app.main import app
from backend.app.rag import agent as agent_module
from backend.app.rag.generation_service import NarsaGenerationService
from backend.app.routes import ask as ask_module


FINAL_TEXT = (
    "Pour obtenir un duplicata du permis :\n"
    "1. Déclarez la perte au commissariat.\n"
    "2. Déposez le dossier en agence avec les frais indiqués."
)


def call_response(*queries: str) -> dict:
    calls = [
        {
            "id": f"call_{index}",
            "type": "function",
            "function": {
                "name": "rechercher_documents",
                "arguments": json.dumps({"requete": q}),
            },
        }
        for index, q in enumerate(queries)
    ]
    return {
        "message": {"role": "assistant", "content": None, "tool_calls": calls},
        "finish_reason": "tool_calls",
    }


def text_response(text: str = FINAL_TEXT) -> dict:
    return {
        "message": {"role": "assistant", "content": text},
        "finish_reason": "stop",
    }


class FakeClient:
    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.calls: list[dict] = []

    def chat(self, model, messages, tools=None, temperature=0.3, max_tokens=1024):
        # Copie : l'agent continue d'allonger la même liste.
        self.calls.append({"model": model, "tools": tools, "messages": list(messages)})
        item = self.script.pop(0)

        if isinstance(item, Exception):
            raise item

        return item


class FakeRetriever:
    def search(self, query, domain, top_k, original_query) -> list[dict]:
        if "introuvable" in query:
            return []
        return [{"filename": f"{domain}.md", "domain": domain, "content": "x"}]

    def _attach_ordered_document_content(self, chunks: list[dict]) -> None:
        for chunk in chunks:
            chunk["document_content"] = f"Document complet {chunk['filename']}"


class FakeRag:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.retriever = FakeRetriever()

    def _filter_chunks(self, chunks: list[dict]) -> list[dict]:
        return chunks

    def _build_sources(self, chunks: list[dict]) -> list[dict]:
        return [{"filename": c["filename"], "domain": c["domain"]} for c in chunks]

    def search(self, question: str, top_k: int) -> dict:
        self.queries.append(question)

        if "introuvable" in question:
            return {"status": "no_context_found", "contexts": [], "sources": []}

        name = "permis.md" if "permis" in question else "tarifs.md"
        return {
            "status": "context_found",
            "contexts": [{"filename": name, "title": name, "content": f"Extrait {name}"}],
            "sources": [{"filename": name, "title": name}],
        }


def make_service(script: list) -> NarsaGenerationService:
    service = NarsaGenerationService.__new__(NarsaGenerationService)
    service.client = FakeClient(script)
    service.model_name = "model-a"
    service.model_chain = ["model-a", "model-b"]
    service._model_blocked_until = {}
    service.quota_cooldown_seconds = 60
    service.rag_service = FakeRag()
    return service


@pytest.fixture
def patch_agent(monkeypatch):
    def install(script: list) -> NarsaGenerationService:
        service = make_service(script)
        monkeypatch.setattr(agent_module, "get_generation_service", lambda: service)
        monkeypatch.setattr(
            agent_module,
            "predict_intent",
            lambda text, top_k: {
                "domain": "permis",
                "intent": "permis_duplicata",
                "confidence": 0.9,
                "needs_clarification": False,
            },
        )
        monkeypatch.setattr(settings, "agent_max_steps", 4)
        return service

    return install


def test_agent_searches_several_times_then_answers(patch_agent):
    service = patch_agent([
        call_response("duplicata permis perte"),
        call_response("tarif duplicata", "introuvable"),
        text_response(),
    ])

    result = agent_module.agent_answer("J'ai perdu mon permis, c'est combien ?", use_cache=False)

    assert result["generated"] is True
    assert result["status"] == "context_found"
    assert result["answer"].startswith("Pour obtenir un duplicata")
    assert [s["filename"] for s in result["sources"]] == ["permis.md", "tarifs.md"]
    assert result["agent"]["used"] is True
    assert result["agent"]["steps"] == 3
    assert [s["requete"] for s in result["agent"]["searches"]] == [
        "duplicata permis perte", "tarif duplicata", "introuvable",
    ]
    assert service.rag_service.queries == ["duplicata permis perte", "tarif duplicata", "introuvable"]
    # Chaque appel d'outil est renvoyé au modèle avant l'étape suivante :
    # système + question, puis (tour du modèle + 1 résultat), (tour + 2 résultats).
    last_messages = service.client.calls[-1]["messages"]
    assert [m["role"] for m in last_messages] == [
        "system", "user", "assistant", "tool", "assistant", "tool", "tool",
    ]
    assert last_messages[-1]["tool_call_id"] == "call_1"


def test_agent_last_step_forbids_tools(patch_agent, monkeypatch):
    service = patch_agent([call_response("permis"), text_response()])
    monkeypatch.setattr(settings, "agent_max_steps", 2)

    result = agent_module.agent_answer("Duplicata du permis ?", use_cache=False)

    first, last = service.client.calls
    assert first["tools"]
    # Dernière étape : aucun outil, une seule demande avec les extraits.
    assert not last["tools"]
    assert [m["role"] for m in last["messages"]] == ["system", "user"]
    assert "Document complet permis.md" in last["messages"][-1]["content"]
    assert result["agent"]["steps"] == 2
    assert result["status"] == "context_found"


def test_tool_result_survives_bad_arguments():
    run = agent_module._AgentRun(service=make_service([]), top_k=3)

    bad_json = {"function": {"name": "rechercher_documents", "arguments": "{pas du json"}}
    unknown = {"function": {"name": "supprimer", "arguments": "{}"}}

    assert json.loads(agent_module._tool_result(run, bad_json))["message"] == "Requête vide."
    assert "erreur" in json.loads(agent_module._tool_result(run, unknown))


def test_agent_ignores_repeated_search(patch_agent):
    service = patch_agent([
        call_response("permis duplicata"),
        call_response("duplicata permis"),
        text_response(),
    ])

    agent_module.agent_answer("Duplicata du permis ?", use_cache=False)

    assert service.rag_service.queries == ["permis duplicata"]


def test_agent_sends_each_document_once(patch_agent):
    patch_agent([
        call_response("permis duplicata"),
        call_response("permis perte"),
        text_response(),
    ])

    result = agent_module.agent_answer("Duplicata du permis ?", use_cache=False)

    assert result["used_contexts_count"] == 1


def test_agent_searches_question_domain_instead_of_off_topic_rescue(
    patch_agent, monkeypatch
):
    service = patch_agent([call_response("conditions permis"), text_response()])
    monkeypatch.setattr(
        service.rag_service,
        "search",
        lambda question, top_k: {
            "status": "context_found",
            "low_confidence_rescue": True,
            "contexts": [{"filename": "panne.md", "domain": "accident", "content": "y"}],
            "sources": [{"filename": "panne.md", "domain": "accident"}],
        },
    )

    result = agent_module.agent_answer("Conditions du permis ?", use_cache=False)

    assert [s["filename"] for s in result["sources"]] == ["permis.md"]
    assert result["low_confidence_rescue"] is False


def test_agent_switches_model_on_quota(patch_agent):
    limit = GroqError("Groq 429 : rate limit", status_code=429, retry_after=7.0)
    service = patch_agent([limit, text_response()])

    result = agent_module.agent_answer("Duplicata du permis ?", use_cache=False)

    assert result["model"] == "model-b"
    # Repos annoncé par Groq (retry-after), pas les 60 s par défaut.
    assert 0 < service._model_blocked_until["model-a"] - time.time() <= 7
    assert result["status"] == "no_context_found"


def test_agent_falls_back_to_classic_pipeline(patch_agent, monkeypatch):
    patch_agent([ValueError("boom")])
    monkeypatch.setattr(
        agent_module,
        "generate_answer",
        lambda **kwargs: {"answer": "classique", "status": "context_found"},
    )

    result = agent_module.agent_answer("Duplicata du permis ?", use_cache=False)

    assert result["answer"] == "classique"
    assert result["agent"] == {"used": False, "fallback_reason": "ValueError: boom"}


def test_ask_route_uses_agent_when_enabled(monkeypatch):
    seen = {}

    def fake_agent(**kwargs):
        seen.update(kwargs)
        return {
            "answer": FINAL_TEXT,
            "status": "context_found",
            "domain": "permis",
            "intent": "permis_duplicata",
            "confidence": 0.9,
            "needs_clarification": False,
            "generated": True,
            "model": "model-a",
            "finish_reason": "STOP",
            "sources": [],
            "agent": {"used": True, "steps": 2, "searches": []},
        }

    monkeypatch.setattr(settings, "agentic_rag", True)
    monkeypatch.setattr(ask_module, "agent_answer", fake_agent)

    response = TestClient(app).post(
        "/ask",
        json={"question": "Quelle est la durée de validité du permis de conduire ?"},
    )

    assert response.status_code == 200
    assert seen["question"] == "Quelle est la durée de validité du permis de conduire ?"
    assert response.json()["metadata"]["agent"]["steps"] == 2
