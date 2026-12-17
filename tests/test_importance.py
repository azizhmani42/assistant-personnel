"""Importance déduite du texte de l'utilisateur (et non recopiée des exemples par le petit LLM)."""
import pytest

from assistant.importance import adjust_importance

USER = "J'ai un rapport à rendre vendredi (priorité haute, 4 h) et un TP demain, 2 h"
LONG = ("J'ai un DS d'IoT le 22 décembre, un rapport à rendre vendredi (priorité haute, 4 h de travail) "
        "et je veux réviser le cloud 3 h cette semaine")


@pytest.mark.parametrize("message, title, llm, expected", [
    (USER, "Rapport", 2, 3),                       # « priorité haute » est dans la phrase du rapport
    (USER, "TP", 3, 2),                            # le LLM a recopié 3 : rien ne le justifie
    (LONG, "Réviser IoT (DS)", 2, 3),              # un DS est toujours important
    (LONG, "Rapport", None, 3),
    (LONG, "Réviser le cloud", 3, 2),
    ("Je dois rendre le TP réseau demain, ça prend 2 h, c'est important.", "TP réseau", 2, 3),
    ("J'ai un exposé vendredi, pas urgent", "Exposé", 3, 1),
    ("J'ai un DS de maths le 15 janvier", "Réviser maths", 2, 3),
    ("Ajoute aussi un TP de réseau pour demain, 2 h", "TP réseau", 3, 2),
    ("J'ai un rapport vendredi. Priorité haute.", "Rapport", 2, 3),   # qualificatif dans une autre phrase
    ("Rapport vendredi, importance 3", "Rapport", None, 3),
    ("Un TP demain, importance 1", "TP", 3, 1),
    ("J'ai un TP demain", "TP", None, 2),
    ("J'ai un rapport IoT (priorité haute) et un rapport cloud", "Rapport cloud", 3, 2),   # mots communs
    ("J'ai un rapport IoT (priorité haute) et un rapport cloud", "Rapport IoT", 2, 3),
])
def test_importance_from_text(message, title, llm, expected):
    assert adjust_importance(title, llm, message) == expected


def test_title_rewritten_by_the_llm_falls_back_to_a_careful_default():
    # le titre « Dossier » n'apparaît pas dans le message : un 3 sans aucune indication devient 2
    assert adjust_importance("Dossier", 3, "Il faut faire la paperasse demain") == 2
    assert adjust_importance("Dossier", 1, "Il faut faire la paperasse demain") == 1


def test_title_rewritten_but_message_has_a_priority_word_keeps_llm_value():
    assert adjust_importance("Dossier", 3, "Il faut faire la paperasse, c'est urgent") == 3
