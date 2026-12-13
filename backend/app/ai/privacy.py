"""
Questions du citoyen sur ses données personnelles (CPS : le chatbot
doit pouvoir y répondre). Réponse locale, tirée de la configuration
réelle : durées de conservation et adresse de contact.
"""

from __future__ import annotations

import unicodedata

from backend.app.core.config import settings


PRIVACY_MARKERS = (
    "donnees personnelles", "mes donnees", "informations personnelles",
    "vie privee", "confidentialite", "rgpd", "09-08", "cndp",
    "supprimer mes", "effacer mes",
    "المعطيات الشخصية", "معطياتي", "البيانات الشخصية", "بياناتي",
    "الخصوصية", "معلوماتي الشخصية",
    "donnees dyali", "ma3lomat dyali", "ma3loumat dyali",
)


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )


def is_privacy_question(question: str) -> bool:
    normalized = _normalize(question or "")
    return any(marker in normalized for marker in PRIVACY_MARKERS)


def _days(days: int, arabic: bool = False) -> str:
    if not days:
        return "حتى طلب الحذف" if arabic else "jusqu'à votre demande de suppression"

    return f"{days} يوماً" if arabic else f"{days} jours"


def privacy_answer(language: str) -> str:
    conversations = settings.conversation_retention_days
    complaints = settings.complaint_retention_days
    contact = settings.privacy_contact

    if language in ("ar", "darija"):
        return (
            "معطياتك الشخصية محمية وفقاً للقانون 09-08.\n\n"
            "- للإجابة على أسئلتك، تتم معالجتها بواسطة خدمة ذكاء "
            "اصطناعي خارجية (Groq) مستضافة خارج المغرب، "
            "وكذلك رسائلك الصوتية لتحويلها إلى نص.\n"
            "- بموافقتك، تُحفظ محادثاتك لتحسين الخدمة لمدة "
            f"{_days(conversations, True)}، ثم تُحذف تلقائياً. بدون "
            "موافقتك، لا يُحفظ محتواها.\n"
            "- تُستعمل معلومات الشكاية فقط لمعالجتها، وتُحذف بعد "
            f"{_days(complaints, True)} من إغلاقها.\n"
            "- يمكنك حذف محادثاتك أو تغيير اختيارك في أي وقت من صفحة "
            "«Confidentialité».\n"
            "- للاطلاع على معطياتك أو تصحيحها أو حذفها، راسلنا على "
            f"{contact}."
        )

    return (
        "Vos données personnelles sont protégées conformément à la "
        "loi 09-08.\n\n"
        "- Pour vous répondre, vos questions sont traitées par un "
        "service d'IA externe (Groq), hébergé hors du Maroc. "
        "Vos messages vocaux aussi, pour être transcrits.\n"
        "- Avec votre accord, vos conversations sont conservées "
        f"{_days(conversations)} pour améliorer le service, puis "
        "supprimées automatiquement. Sans votre accord, leur contenu "
        "n'est pas conservé.\n"
        "- Les informations d'une réclamation servent uniquement à la "
        f"traiter. Elles sont supprimées {_days(complaints)} après sa "
        "clôture.\n"
        "- Vous pouvez effacer vos conversations ou changer d'avis à "
        "tout moment sur la page « Confidentialité ».\n"
        "- Pour accéder à vos données, les rectifier ou les faire "
        f"supprimer, écrivez à {contact}."
    )
