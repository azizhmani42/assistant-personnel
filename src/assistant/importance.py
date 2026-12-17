"""Importance d'une tâche déduite du TEXTE de l'utilisateur.

Le petit LLM recopie parfois l'importance des exemples du prompt (un TP « normal » reçoit 3).
On cherche donc dans la phrase de l'utilisateur, au niveau de la tâche concernée, des mots comme
« priorité haute », « important », « pas urgent », « DS »... Le LLM ne sert plus que de repli.
"""
from __future__ import annotations

import re
from typing import Optional

from .dates import plain

_ITEM = r"(?:un|une|le|la|les|mon|ma|mes|des|du|je|j'|aussi|ensuite)\b"
# Une nouvelle tâche commence après « ; », « . », « puis », « , un… » ou « et un… »
_SPLIT = re.compile(rf"[;.]|\s+puis\s+|,\s+(?={_ITEM})|\s+et\s+(?={_ITEM})")

_LOW = re.compile(r"\b(pas urgent|pas important|peu important|sans urgence|pas presse|"
                  r"priorite basse|basse priorite|faible importance|importance (?:1|basse|faible)|"
                  r"quand j'ai le temps|si j'ai le temps)\b")
_HIGH = re.compile(r"\b(priorite haute|haute priorite|prioritaire|tres important|importante?|urgente?|"
                   r"crucial|cruciale|essentiel|essentielle|importance (?:3|haute|maximale)|haute importance)\b")
_MID = re.compile(r"\b(priorite normale|priorite moyenne|importance (?:2|normale|moyenne))\b")
_EXAM = re.compile(r"\b(ds|examens?|partiels?|concours|controles?)\b")

_STOP = {"le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "au", "aux", "en", "et",
         "pour", "sur", "avec", "reviser", "rendre", "preparer", "faire", "finir", "terminer"}


def _level(clause: str) -> Optional[int]:
    """1, 2 ou 3 si la phrase exprime une importance, sinon None."""
    if _LOW.search(clause):
        return 1
    if _HIGH.search(clause):
        return 3
    if _MID.search(clause):
        return 2
    return None


def _clauses(message: str) -> list[str]:
    """Découpe le message en morceaux (un par tâche). Un morceau très court qui n'est qu'un
    qualificatif (« Priorité haute. ») est rattaché au morceau précédent."""
    text = plain(message).replace("’", "'")
    parts = [p.strip() for p in _SPLIT.split(text) if p and p.strip()]
    merged: list[str] = []
    for part in parts:
        if merged and _level(part) is not None and len(part.split()) <= 3:
            merged[-1] += " " + part
        else:
            merged.append(part)
    return merged


def adjust_importance(title: str, llm_importance: Optional[int], message: str) -> Optional[int]:
    """Importance finale d'une tâche (1 à 3), ou None si rien n'est connu (le défaut 2 s'applique)."""
    clauses = _clauses(message)
    tokens = [t for t in re.findall(r"[a-z0-9]+", plain(title)) if t not in _STOP and len(t) >= 2]
    counts = [sum(bool(re.search(rf"\b{re.escape(t)}\b", c)) for t in tokens) for c in clauses]
    best = max(counts, default=0)
    if best > 0:                                       # on garde le(s) morceau(x) qui parlent de CETTE tâche
        matched = [c for c, n in zip(clauses, counts) if n == best]
        levels = [lv for c in matched if (lv := _level(c)) is not None]
        if 1 in levels:
            return 1
        if 3 in levels:
            return 3
        if 2 in levels:
            return 2
        if any(_EXAM.search(c) for c in matched):      # un DS ou un examen est toujours important
            return 3
        return 2                                       # aucune indication : importance normale
    # Titre introuvable dans le message (reformulé par le LLM) : repli prudent
    whole = " ".join(clauses)
    if _level(whole) is not None or _EXAM.search(whole):
        return llm_importance
    return 2 if llm_importance == 3 else llm_importance
