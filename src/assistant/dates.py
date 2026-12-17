"""Résolution de dates en français, en pur Python (le petit LLM ne sait pas calculer les dates).

Le LLM recopie l'échéance telle que l'utilisateur l'écrit (« vendredi », « 22 décembre »,
« demain »...) et ce module la convertit en vraie date.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date, timedelta
from typing import Optional

JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = {"janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7,
        "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12}


def plain(text: str) -> str:
    """Minuscules sans accents : « Décembre » -> « decembre »."""
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def _next_year_if_past(day: int, month: int, year: Optional[int], today: date) -> date:
    if year is not None:
        return date(year + 2000 if year < 100 else year, month, day)
    d = date(today.year, month, day)
    return d if d >= today else date(today.year + 1, month, day)


def resolve_date(text: str, today: date) -> Optional[date]:
    """Convertit une expression de date en date. Renvoie None si elle n'est pas reconnue."""
    t = plain(text).strip()
    try:
        # 1) format ISO : 2026-12-22
        m = re.match(r"(\d{4})-(\d{2})-(\d{2})", t)
        if m:
            return date(int(m[1]), int(m[2]), int(m[3]))
        # 2) 22/12 ou 22/12/2026
        m = re.search(r"\b(\d{1,2})[/.-](\d{1,2})(?:[/.-](\d{2,4}))?\b", t)
        if m:
            return _next_year_if_past(int(m[1]), int(m[2]), int(m[3]) if m[3] else None, today)
        # 3) « 22 décembre », « 1er janvier 2027 »
        m = re.search(r"\b(\d{1,2})(?:er)?\s+(" + "|".join(MOIS) + r")(?:\s+(\d{4}))?\b", t)
        if m:
            return _next_year_if_past(int(m[1]), MOIS[m[2]], int(m[3]) if m[3] else None, today)
    except ValueError:                                   # 31/02 par exemple
        return None
    # 4) expressions relatives
    if "apres-demain" in t or "apres demain" in t:
        return today + timedelta(days=2)
    if "demain" in t:
        return today + timedelta(days=1)
    if "aujourd" in t:
        return today
    m = re.search(r"dans\s+(\d+)\s+(jour|semaine)", t)
    if m:
        return today + timedelta(days=int(m[1]) * (7 if m[2] == "semaine" else 1))
    sunday = today + timedelta(days=6 - today.weekday())
    if "semaine prochaine" in t:
        return sunday + timedelta(days=7)
    if "semaine" in t:                                   # « cette semaine », « fin de semaine »
        return sunday
    # 5) nom de jour : prochaine occurrence (aujourd'hui compris, sauf « prochain »)
    for i, name in enumerate(JOURS):
        if re.search(rf"\b{name}\b", t):
            delta = (i - today.weekday()) % 7
            if delta == 0 and "prochain" in t:
                delta = 7
            return today + timedelta(days=delta)
    return None
