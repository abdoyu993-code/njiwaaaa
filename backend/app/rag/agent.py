"""
RAG agentique : le modèle mène lui-même ses recherches.

Au lieu d'une recherche unique faite avant la génération, le
modèle dispose d'un outil `rechercher_documents` qu'il appelle
autant de fois que nécessaire (dans la limite de
`AGENT_MAX_STEPS`), en reformulant si les extraits ne suffisent
pas, puis rédige sa réponse à partir de ce qu'il a trouvé.

L'agent n'a que des outils en lecture seule. En cas d'échec
(pas de clé, quota épuisé partout, erreur), la question repart
dans le pipeline classique `generate_answer`.
"""

from __future__ import annotations

import json
from time import perf_counter
from typing import Any

from backend.app.ai.language import response_instruction
from backend.app.classifier.classifier_service import (
    predict_intent,
)
from backend.app.core.config import settings
from backend.app.rag import answer_cache
from backend.app.rag.generation_service import (
    DEFAULT_TOP_K,
    NarsaGenerationService,
    _QuotaExceeded,
    generate_answer,
    get_generation_service,
)
from backend.app.rag.rag_service import (
    DEFAULT_CLARIFICATION_THRESHOLD,
)


SEARCH_TOOL_NAME = "rechercher_documents"
MAX_EXCERPTS_PER_SEARCH = 3
# Le modèle lit des documents entiers ; le plus long fait 5,1 Ko.
MAX_EXCERPT_CHARS = 6000

# Réponse finale plus le court raisonnement de gpt-oss.
AGENT_MAX_TOKENS = 1500

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": SEARCH_TOOL_NAME,
        "description": (
            "Recherche dans les documents officiels de la NARSA "
            "(permis de conduire, carte grise, immatriculation, "
            "visite technique, amendes et infractions, sécurité "
            "routière, réclamations). Retourne les extraits les "
            "plus pertinents. La requête doit être en français."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "requete": {
                    "type": "string",
                    "description": (
                        "Requête de recherche courte et précise, "
                        "en français, centrée sur une seule "
                        "démarche ou un seul sujet."
                    ),
                },
            },
            "required": ["requete"],
        },
    },
}


ANSWER_RULES = """
Règles de réponse :
1. Fonde ta réponse uniquement sur les extraits des documents ; n'utilise pas tes connaissances générales.
2. Si une information demandée n'apparaît dans aucun extrait, dis qu'elle n'est pas disponible dans les documents.
3. Réponds directement, avec des phrases courtes et sans longue introduction.
4. Utilise une liste numérotée pour une procédure et une liste à puces pour les documents nécessaires.
5. Mentionne délais, montants et conditions uniquement s'ils figurent dans les extraits.
6. Ne mentionne jamais l'outil, la recherche, les extraits, les scores ni le fonctionnement technique.
7. Ne crée aucune section de sources, ne cite aucun nom de fichier ni chemin.
8. Ne dis pas que tu es l'assistant officiel de la NARSA.
9. Limite généralement la réponse à 3 à 7 points essentiels et ne coupe jamais une phrase.
""".strip()


def _synthesis_instruction(language: str) -> str:
    # Sans mention de l'outil : sinon le modèle tente un appel
    # alors qu'aucun outil n'est déclaré.
    return (
        "Tu es un assistant d'information spécialisé dans les "
        "services de la NARSA au Maroc. Rédige la réponse finale "
        "à partir des extraits fournis.\n\n"
        f"Langue de la réponse : {response_instruction(language)}\n\n"
        f"{ANSWER_RULES}"
    )


def _system_instruction(language: str, max_steps: int) -> str:
    return f"""
Tu es un assistant d'information spécialisé dans les services de la NARSA au Maroc.

Méthode de travail :
- Pour toute question sur une démarche, un document, un délai, un montant ou une règle, appelle d'abord l'outil {SEARCH_TOOL_NAME} avec une requête en français.
- Si les extraits ne répondent pas à toute la question, relance une recherche reformulée ou ciblée sur la partie manquante. Une question qui porte sur plusieurs sujets demande une recherche par sujet.
- Dès que les extraits couvrent la question, rédige la réponse sans nouvelle recherche.
- Tu disposes d'au plus {max_steps} étapes : ne répète pas une recherche identique.
- Pour une simple salutation ou un message hors du champ de la NARSA, réponds brièvement sans rechercher et rappelle ce que tu peux faire.
- Pour suivre une réclamation, oriente le citoyen vers la page « Suivi de réclamation » du portail (référence et adresse email).

Langue de la réponse : {response_instruction(language)}

{ANSWER_RULES}
""".strip()


def _source_key(source: dict[str, Any]) -> str:
    return str(
        source.get("filename")
        or source.get("relative_path")
        or source.get("title")
        or ""
    )


class _AgentRun:
    """État d'une exécution : extraits et sources accumulés."""

    def __init__(
        self,
        service: NarsaGenerationService,
        top_k: int,
        domain: str | None = None,
    ) -> None:
        self.service = service
        self.top_k = top_k
        # Domaine de la question quand le classifieur en est sûr.
        self.domain = domain
        self.contexts: list[dict[str, Any]] = []
        self.sources: list[dict[str, Any]] = []
        self.searches: list[dict[str, Any]] = []
        self.retrieval_time_ms = 0.0
        self.low_confidence_rescue = False
        self._seen_queries: set[str] = set()

    def excerpts_text(self) -> str:
        if not self.contexts:
            return "(aucun extrait trouvé)"

        return "\n\n".join(
            f"[EXTRAIT {index}]\n"
            + (context.get("content") or "").strip()[:MAX_EXCERPT_CHARS]
            for index, context in enumerate(self.contexts, start=1)
        )

    def search(self, query: str) -> dict[str, Any]:
        query = (query or "").strip()

        if len(query) < 2:
            return {"resultats": [], "message": "Requête vide."}

        normalized = " ".join(sorted(query.lower().split()))

        if normalized in self._seen_queries:
            return {
                "resultats": [],
                "message": (
                    "Recherche déjà effectuée : utilise les extraits "
                    "déjà obtenus ou réponds."
                ),
            }

        self._seen_queries.add(normalized)

        rag = self.service.rag_service
        started_at = perf_counter()
        result = rag.search(question=query, top_k=self.top_k)
        status = result.get("status")
        contexts = result.get("contexts") or []
        sources = result.get("sources") or []
        rescued = bool(result.get("low_confidence_rescue"))

        if self.domain and (rescued or status != "context_found"):
            # Les requêtes en mots-clés du modèle déroutent le
            # classifieur : demande de précision, ou recherche de
            # secours hors sujet (équipements d'urgence pour une
            # immatriculation). On cherche dans le domaine, sûr, de
            # la question du citoyen.
            contexts = rag._filter_chunks(
                chunks=rag.retriever.search(
                    query=query,
                    domain=self.domain,
                    top_k=self.top_k,
                    original_query=query,
                )
            )
            sources = rag._build_sources(chunks=contexts)
            status = "context_found" if contexts else "no_context_found"
            rescued = False

        self.retrieval_time_ms += (perf_counter() - started_at) * 1000
        found = status == "context_found"
        self.searches.append(
            {
                "requete": query,
                "status": status,
                "resultats": len(contexts),
            }
        )

        if not found:
            return {
                "resultats": [],
                "message": (
                    "Aucun extrait pertinent pour cette requête. "
                    "Reformule-la ou cible un autre aspect."
                ),
            }

        if rescued:
            self.low_confidence_rescue = True

        given = {_source_key(context) for context in self.contexts}
        contexts = [
            context
            for context in self.service._select_distinct_contexts(
                contexts=contexts,
                limit=MAX_EXCERPTS_PER_SEARCH,
            )
            if _source_key(context) not in given
        ]

        # Le document entier plutôt que des morceaux : les extraits
        # découpés cachaient des pièces à fournir et des délais.
        rag.retriever._attach_ordered_document_content(contexts)

        for context in contexts:
            context["content"] = (
                context.get("document_content") or context.get("content")
            )

        self.contexts.extend(contexts)

        known = {_source_key(source) for source in self.sources}

        for source in sources:
            key = _source_key(source)

            if key not in known:
                known.add(key)
                self.sources.append(source)

        if not contexts:
            return {
                "resultats": [],
                "message": (
                    "Ces documents ont déjà été fournis plus haut : "
                    "utilise-les ou réponds."
                ),
            }

        return {
            "resultats": [
                {
                    "titre": context.get("title") or "Document NARSA",
                    "extrait": (
                        (context.get("content") or "").strip()
                    )[:MAX_EXCERPT_CHARS],
                }
                for context in contexts
            ]
        }


def generate_with_fallback(
    service: NarsaGenerationService,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Un appel au modèle, en basculant si la limite du modèle courant
    est atteinte (même chaîne de repli que le pipeline).
    """
    models = service._candidate_models()

    if not models:
        raise RuntimeError("Aucun modèle disponible.")

    last_error: Exception | None = None

    for model in models:
        try:
            response = service.client.chat(
                model=model,
                messages=messages,
                tools=tools,
                max_tokens=AGENT_MAX_TOKENS,
            )
            service.model_name = model
            return response

        except Exception as error:
            status_code = service._get_status_code(error=error)

            if service._is_quota_error(
                error=error,
                status_code=status_code,
            ):
                last_error = error
                service._block_model(model=model, error=error)
                continue

            raise

    raise _QuotaExceeded(last_error or RuntimeError("quota"))


def _tool_result(run: _AgentRun, call: dict[str, Any]) -> str:
    function = call.get("function") or {}

    if function.get("name") != SEARCH_TOOL_NAME:
        return json.dumps({"erreur": "Outil inconnu."}, ensure_ascii=False)

    # Arguments en JSON texte : illisibles, ils valent une requête vide.
    try:
        query = json.loads(function.get("arguments") or "{}").get("requete", "")
    except (ValueError, AttributeError):
        query = ""

    return json.dumps(run.search(str(query)), ensure_ascii=False)


def _run_agent(
    service: NarsaGenerationService,
    question: str,
    top_k: int,
    language: str,
    search_question: str | None,
    max_steps: int,
    domain: str | None = None,
) -> dict[str, Any]:
    run = _AgentRun(service=service, top_k=top_k, domain=domain)

    user_text = question

    if search_question and search_question.strip() != question.strip():
        user_text += (
            "\n\n(Traduction française pour la recherche : "
            f"{search_question.strip()})"
        )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _system_instruction(language, max_steps)},
        {"role": "user", "content": user_text},
    ]

    steps = 0
    response: dict[str, Any] = {}
    answered = False

    # Les premières étapes peuvent appeler l'outil ; la dernière
    # est réservée à la rédaction.
    for step in range(1, max_steps):
        steps = step
        response = generate_with_fallback(service, messages, tools=[SEARCH_TOOL])
        message = response.get("message") or {}
        calls = message.get("tool_calls") or []

        if not calls:
            answered = True
            break

        messages.append(
            {
                "role": "assistant",
                "content": message.get("content") or "",
                "tool_calls": calls,
            }
        )
        messages.extend(
            {
                "role": "tool",
                "tool_call_id": call.get("id"),
                "content": _tool_result(run, call),
            }
            for call in calls
        )

    if not answered:
        # Le modèle voulait encore chercher : on lui retire
        # l'outil et il rédige avec les extraits rassemblés.
        steps += 1
        response = generate_with_fallback(
            service,
            [
                {"role": "system", "content": _synthesis_instruction(language)},
                {
                    "role": "user",
                    "content": (
                        f"Question du citoyen :\n{user_text}\n\n"
                        "Extraits des documents NARSA :\n"
                        f"{run.excerpts_text()}\n\n"
                        "Rédige maintenant la réponse finale."
                    ),
                },
            ],
        )

    finish_reason = service._extract_finish_reason(response=response)
    answer_text = service._sanitize_answer(
        service._extract_response_text(response=response)
    )

    if not service._is_complete_answer(
        answer_text,
        finish_reason=finish_reason,
    ):
        raise RuntimeError(
            "Réponse de l'agent incomplète "
            f"({finish_reason or 'raison inconnue'})."
        )

    return {
        "answer": answer_text,
        "finish_reason": finish_reason,
        "steps": steps,
        "run": run,
    }


def agent_answer(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    use_cache: bool = True,
    language: str = "fr",
    search_question: str | None = None,
) -> dict[str, Any]:
    """
    Même contrat que `generate_answer`, réponse produite par l'agent.
    """
    cleaned_question = question.strip()

    if len(cleaned_question) < 2:
        raise ValueError(
            "La question doit contenir au moins 2 caractères."
        )

    if use_cache:
        cached = answer_cache.get(
            question=question,
            top_k=top_k,
            language=language,
        )

        if cached is not None:
            cached["cached"] = True
            cached["generation_time_ms"] = 0.0
            cached["classification_time_ms"] = 0.0
            cached["retrieval_time_ms"] = 0.0
            return cached

    service = get_generation_service()

    def fallback(reason: str) -> dict[str, Any]:
        print("Agent RAG indisponible, pipeline classique :", reason)
        result = generate_answer(
            question=question,
            top_k=top_k,
            use_cache=use_cache,
            language=language,
            search_question=search_question,
        )
        result["agent"] = {"used": False, "fallback_reason": reason}
        return result

    if not service.generation_available:
        return fallback("génération indisponible")

    total_started_at = perf_counter()

    # Domaine et intention servent aux statistiques, aux
    # formulaires proposés et aux questions associées.
    classification_started_at = perf_counter()
    classification = predict_intent(
        text=(search_question or cleaned_question),
        top_k=3,
    )
    classification_time_ms = (perf_counter() - classification_started_at) * 1000
    confidence = float(classification["confidence"])
    uncertain = (
        classification["needs_clarification"]
        or confidence < DEFAULT_CLARIFICATION_THRESHOLD
    )

    generation_started_at = perf_counter()

    try:
        outcome = _run_agent(
            service=service,
            question=cleaned_question,
            top_k=top_k,
            language=language,
            search_question=search_question,
            max_steps=settings.agent_max_steps,
            domain=None if uncertain else classification["domain"],
        )
    except Exception as error:
        return fallback(f"{type(error).__name__}: {error}")

    run: _AgentRun = outcome["run"]

    result = {
        "question": cleaned_question,
        "answer": outcome["answer"],
        "status": "context_found" if run.contexts else "no_context_found",
        "domain": classification["domain"],
        "intent": classification["intent"],
        "confidence": confidence,
        "needs_clarification": False,
        # Pas de formulaire PDF sur une intention incertaine.
        "low_confidence_rescue": uncertain or run.low_confidence_rescue,
        "classification": classification,
        "retrieval_query": "; ".join(
            search["requete"] for search in run.searches
        ) or None,
        "sources": run.sources,
        "generated": True,
        "model": service.model_name,
        "finish_reason": outcome["finish_reason"],
        "generation_attempts": outcome["steps"],
        "used_contexts_count": len(run.contexts),
        "classification_time_ms": round(classification_time_ms, 2),
        "retrieval_time_ms": round(run.retrieval_time_ms, 2),
        "generation_time_ms": round(
            (perf_counter() - generation_started_at) * 1000
            - run.retrieval_time_ms,
            2,
        ),
        "total_time_ms": round(
            (perf_counter() - total_started_at) * 1000,
            2,
        ),
        "extractive": False,
        "cached": False,
        "agent": {
            "used": True,
            "steps": outcome["steps"],
            "searches": run.searches,
        },
    }

    if use_cache and run.contexts:
        answer_cache.store(
            question=question,
            top_k=top_k,
            result=result,
            language=language,
        )

    return result
