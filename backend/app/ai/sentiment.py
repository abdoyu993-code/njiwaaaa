"""
Ressenti de l'usager, par lexique : chaque mot ou expression est
assigné à un sentiment (CPS, analyse de verbatim).

L'analyse est locale : le message ne quitte pas le serveur. Le
lexique couvre le français, l'arabe, la darija en lettres arabes et
l'arabizi. Il ne retient que des marques nettes d'émotion : une
question administrative neutre (« j'ai perdu mon permis ») ne doit
pas passer pour de la colère.
"""

from __future__ import annotations

import re
from typing import Any


NEGATIVE = (
    # Français
    "inadmissible", "inacceptable", "scandale", "scandaleux",
    "honteux", "honte", "nul", "lamentable", "ridicule",
    "ras le bol", "ras-le-bol", "marre", "j'en ai assez",
    "je n'en peux plus", "énervé", "énervée", "enerve", "enervee",
    "furieux", "furieuse", "en colère", "en colere", "déçu",
    "déçue", "decu", "decue", "déception", "deception", "agacé",
    "agacée", "agace", "insupportable", "n'importe quoi",
    "personne ne répond", "personne ne repond", "aucune réponse",
    "aucune reponse", "toujours rien", "toujours pas",
    "ça ne marche pas", "ca ne marche pas", "rien ne marche",
    "incompétent", "incompétents", "incompetent", "incompetents",
    "arnaque", "perte de temps", "perdu mon temps", "injuste",
    "injustice", "pas normal",
    # Arabe et darija
    "حشومة", "عيب", "فضيحة", "ظلم", "غير مقبول", "معصب", "معصبة",
    "عصبني", "زعفان", "غاضب", "مستاء", "سئمت", "عييت", "عيينا",
    "تقلقت", "خايب", "خايبة", "نصابة", "شفارة", "ضيعت الوقت",
    "حتى واحد ما جاوب", "ماكاين حتى جواب",
    # Arabizi
    "7chouma", "hchouma", "fdi7a", "m3esseb", "m3asseb", "m9ele9",
    "mqelleq", "3yit", "3yina", "3ya9tou", "khayb", "khayeb",
    "zbel", "nsaba", "chfara", "dey3t lwe9t",
)

POSITIVE = (
    "merci", "parfait", "super", "génial", "genial", "excellent",
    "bravo", "très utile", "tres utile", "satisfait", "satisfaite",
    "شكرا", "شكراً", "مزيان", "زوين", "ممتاز", "الله يجازيك",
    "بارك الله فيك", "تبارك الله",
    "chokran", "choukran", "mzyan", "mezyan", "zwin", "tbarkellah",
    "lah yjazik", "baraka lah fik",
)

# Phrase d'empathie placée avant la réponse d'un usager mécontent.
EMPATHY = {
    "fr": (
        "Je comprends votre agacement, je vais faire de mon mieux "
        "pour vous aider."
    ),
    "ar": "أتفهم انزعاجك، وسأبذل قصارى جهدي لمساعدتك.",
    "darija": "فاهم بلي راك مقلق، غادي نعاونك قد ما نقدر.",
    "arabizi": "Fahem bli nta m9ele9, ghadi n3awnek 9ed ma n9der.",
}


def _pattern(words: tuple[str, ...]) -> re.Pattern[str]:
    # Les plus longues d'abord : « toujours pas » avant « pas ».
    alternatives = sorted(words, key=len, reverse=True)
    return re.compile(
        r"(?<!\w)(" + "|".join(map(re.escape, alternatives)) + r")(?!\w)"
    )


_NEGATIVE = _pattern(NEGATIVE)
_POSITIVE = _pattern(POSITIVE)


def analyze_sentiment(text: str) -> dict[str, Any]:
    """
    Retourne le ressenti (`negatif`, `neutre` ou `positif`) et les
    mots qui l'ont déterminé.
    """
    raw = text or ""
    normalized = raw.lower().replace("’", "'")

    negative = _NEGATIVE.findall(normalized)
    positive = _POSITIVE.findall(normalized)
    score = len(positive) - len(negative)

    # Ponctuation appuyée ou message en majuscules : la colère
    # s'intensifie, mais seulement si elle est déjà exprimée.
    letters = [char for char in raw if char.isalpha() and char.isascii()]
    shouting = len(letters) >= 8 and sum(
        char.isupper() for char in letters
    ) / len(letters) > 0.7

    if negative and ("!!" in raw or "??" in raw or shouting):
        score -= 1

    label = "negatif" if score < 0 else "positif" if score > 0 else "neutre"

    return {
        "label": label,
        "score": score,
        "mots": sorted(set(negative + positive)),
    }


def empathy_sentence(language: str) -> str:
    return EMPATHY.get(language, EMPATHY["fr"])
