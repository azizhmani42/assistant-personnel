"""Résolution des dates françaises (le LLM recopie, le code calcule)."""
from datetime import date

import pytest

from assistant.dates import resolve_date

TODAY = date(2026, 12, 16)   # mercredi


@pytest.mark.parametrize("text, expected", [
    ("vendredi", date(2026, 12, 18)),
    ("Vendredi prochain", date(2026, 12, 18)),
    ("mercredi", TODAY),                         # même jour : aujourd'hui
    ("mercredi prochain", date(2026, 12, 23)),
    ("demain", date(2026, 12, 17)),
    ("après-demain", date(2026, 12, 18)),
    ("aujourd'hui", TODAY),
    ("cette semaine", date(2026, 12, 20)),       # dimanche
    ("la semaine prochaine", date(2026, 12, 27)),
    ("dans 3 jours", date(2026, 12, 19)),
    ("dans 2 semaines", date(2026, 12, 30)),
    ("22 décembre", date(2026, 12, 22)),
    ("le 1er janvier", date(2027, 1, 1)),        # année suivante
    ("15 décembre", date(2027, 12, 15)),         # déjà passé cette année -> l'an prochain
    ("22/12", date(2026, 12, 22)),
    ("05/01/2027", date(2027, 1, 5)),
    ("2026-12-22", date(2026, 12, 22)),
    ("vendredi 18 décembre", date(2026, 12, 18)),
])
def test_resolve_date(text, expected):
    assert resolve_date(text, TODAY) == expected


@pytest.mark.parametrize("text", ["blabla", "", "31/02", "32 décembre"])
def test_unknown_expression_returns_none(text):
    assert resolve_date(text, TODAY) is None
