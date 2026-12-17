"""Outils communs aux tests : un faux LLM, une base temporaire, une heure fixe."""
import json
from datetime import datetime

import pytest

from assistant.config import Settings
from assistant.fake_llm import FakeLLM
from assistant.graph import build_graph, run_turn

NOW = datetime(2026, 12, 16, 10, 0)        # mercredi 16/12/2026, 10h00 (heure fixe = tests reproductibles)


@pytest.fixture
def settings(tmp_path):
    """Réglages par défaut (le .env n'est pas lu) avec une base SQLite jetable."""
    return Settings(db_path=tmp_path / "test.db")


@pytest.fixture
def ask(settings):
    """ask(sortie_du_llm) simule un message : le faux LLM renvoie `sortie_du_llm` (dict ou texte).

    La base est conservée d'un appel à l'autre : on peut enchaîner plusieurs messages.
    """
    def _ask(llm_output, text_reply="Bonjour !", now=NOW, message="message de test", **overrides):
        raw = llm_output if isinstance(llm_output, str) else json.dumps(llm_output)
        llm_json, llm_text = FakeLLM([raw]), FakeLLM([text_reply])
        from dataclasses import replace
        graph = build_graph(llm_json, llm_text, replace(settings, **overrides))
        state = run_turn(graph, message, now)
        state["_llm_json"], state["_llm_text"] = llm_json, llm_text      # pour compter les appels
        return state
    return _ask


# message réaliste qui correspond à ADD_RAPPORT (l'importance est déduite de ce texte)
ADD_RAPPORT_MESSAGE = ("J'ai un rapport IoT pour vendredi (priorité haute, 4 h), un rapport cloud pour samedi, "
                       "3 h, et je dois réviser statistiques pour le DS du 22 décembre, 2 h")
ADD_RAPPORT = {"intent": "add_tasks", "tasks": [
    {"title": "Rapport IoT", "due": "vendredi", "duration_h": 4, "importance": 3},
    {"title": "Rapport cloud", "due": "samedi", "duration_h": 3, "importance": 2},
    {"title": "Réviser statistiques", "due": "22 décembre", "duration_h": 2, "importance": 3},
]}
