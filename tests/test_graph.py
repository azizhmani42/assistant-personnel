"""Tests du graphe LangGraph et des nœuds, avec un FAUX LLM (aucun Ollama nécessaire)."""
import json
from dataclasses import replace

import pytest

from assistant import db
from assistant.fake_llm import FakeLLM
from assistant.graph import build_graph, run_turn
from conftest import ADD_RAPPORT, ADD_RAPPORT_MESSAGE, NOW


def todo_titles(settings):
    return [t["title"] for t in db.list_tasks(settings.db_path, "todo")]


# ------------------------------------------------------------------ ajout + planification
def test_add_tasks_saves_them_and_plans(ask, settings):
    state = ask(ADD_RAPPORT, message=ADD_RAPPORT_MESSAGE)
    tasks = {t["title"]: t for t in db.list_tasks(settings.db_path)}
    assert set(tasks) == {"Rapport IoT", "Rapport cloud", "Réviser statistiques"}
    assert str(tasks["Rapport IoT"]["due"]) == "2026-12-18"          # « vendredi » résolu par le code
    assert tasks["Rapport IoT"]["importance"] == 3
    assert db.load_plan(settings.db_path)
    assert "Planning calculé" in state["reply"]
    assert state["_llm_text"].calls == []                             # réponse construite par le code


def test_importance_comes_from_the_user_text_not_from_the_llm_copy(ask, settings):
    """Le LLM a mis 3 partout (copie de l'exemple) : seul le rapport « priorité haute » garde 3."""
    llm = {"intent": "add_tasks", "tasks": [
        {"title": "Rapport", "due": "vendredi", "duration_h": 4, "importance": 3},
        {"title": "TP", "due": "demain", "duration_h": 2, "importance": 3}]}
    ask(llm, message="J'ai un rapport à rendre vendredi (priorité haute, 4 h) et un TP demain, 2 h")
    assert {t["title"]: t["importance"] for t in db.list_tasks(settings.db_path)} == {"Rapport": 3, "TP": 2}


def test_missing_duration_and_importance_get_defaults(ask, settings):
    ask({"intent": "add_tasks", "tasks": [{"title": "Lecture"}]})
    task = db.list_tasks(settings.db_path)[0]
    assert (task["duration_h"], task["importance"], task["due"]) == (1.0, 2, None)


def test_same_title_updates_instead_of_duplicating(ask, settings):
    ask(ADD_RAPPORT)
    ask({"intent": "add_tasks", "tasks": [{"title": "rapport iot", "due": "lundi", "duration_h": 6}]})
    assert len(db.list_tasks(settings.db_path)) == 3


def test_data_survives_between_sessions(ask, settings):
    ask(ADD_RAPPORT)
    state = ask({"intent": "show"})                                    # nouveau graphe, même base
    assert "Rapport IoT" in state["details"]


# ------------------------------------------------------------------ show / plan sans LLM de rédaction
def test_show_does_not_call_the_text_llm(ask):
    ask(ADD_RAPPORT)
    state = ask({"intent": "show"})
    assert state["_llm_text"].calls == []
    assert "3 tâche(s)" in state["reply"]


def test_plan_recomputes_and_stores_sessions(ask, settings):
    ask(ADD_RAPPORT)
    db.save_plan(settings.db_path, [])                                  # on vide le planning
    ask({"intent": "plan"})
    assert db.load_plan(settings.db_path)


# ------------------------------------------------------------------ complete / postpone / préférences
def test_complete_marks_done_and_removes_its_sessions(ask, settings):
    ask(ADD_RAPPORT)
    state = ask({"intent": "complete", "target": "REVISER statistiques"})   # casse et accents tolérés
    assert "Tâche terminée" in state["reply"]
    assert "Réviser statistiques" not in todo_titles(settings)
    assert all(s["title"] != "Réviser statistiques" for s in db.load_plan(settings.db_path))


def test_complete_ambiguous_asks_which_one(ask, settings):
    ask(ADD_RAPPORT)
    state = ask({"intent": "complete", "target": "rapport"})
    assert "Plusieurs tâches" in state["reply"]
    assert len(todo_titles(settings)) == 3


def test_complete_unknown_task_lists_the_todo_ones(ask):
    ask(ADD_RAPPORT)
    state = ask({"intent": "complete", "target": "jardinage"})
    assert "Je ne trouve pas" in state["reply"] and "Rapport IoT" in state["reply"]


def test_postpone_changes_due_date_and_replans(ask, settings):
    ask(ADD_RAPPORT)
    state = ask({"intent": "postpone", "target": "rapport iot", "new_due": "lundi"})
    task = next(t for t in db.list_tasks(settings.db_path) if t["title"] == "Rapport IoT")
    assert str(task["due"]) == "2026-12-21"
    assert "ven. 18/12 -> lun. 21/12" in state["reply"]


def test_postpone_without_date_asks_for_it(ask):
    ask(ADD_RAPPORT)
    state = ask({"intent": "postpone", "target": "rapport iot"})
    assert "Pour quelle date" in state["reply"]


def test_preferences_are_stored_and_used_by_the_planner(ask, settings):
    ask(ADD_RAPPORT)
    state = ask({"intent": "set_preferences", "work_start": "14:00", "work_end": "18:00",
                 "max_hours_per_day": 2})
    assert "14:00 à 18:00" in state["reply"]
    assert db.get_preferences(settings.db_path)["work_start"] == "14:00"
    plan = db.load_plan(settings.db_path)
    assert plan and all(s["start"].hour >= 14 for s in plan)


@pytest.mark.parametrize("prefs, expected", [
    ({"work_start": "20:00"}, "après l'heure de début"),
    ({"max_hours_per_day": 30}, "entre 0,5 h et 16 h"),
    ({}, "Préférences actuelles"),
])
def test_invalid_or_missing_preferences(ask, prefs, expected):
    state = ask({"intent": "set_preferences", **prefs})
    assert expected in state["reply"]


# ------------------------------------------------------------------ surcharge et alertes
def test_overload_is_reported_and_stored_then_cleared(ask, settings):
    state = ask({"intent": "add_tasks", "tasks": [
        {"title": "Gros rapport", "due": "demain", "duration_h": 14, "importance": 3}]})
    assert "SURCHARGE" in state["reply"] and "il manque 2 h" in state["reply"]
    assert db.load_alerts(settings.db_path)
    # fenêtre 9h-20h et 8 h max par jour : 2 jours suffisent pour 14 h (les pauses sont comprises)
    ask({"intent": "set_preferences", "work_end": "20:00", "max_hours_per_day": 8})
    assert db.load_alerts(settings.db_path) == []


# ------------------------------------------------------------------ robustesse du LLM
def test_invalid_json_gets_one_retry(settings):
    llm_json = FakeLLM(["ceci n'est pas du json", json.dumps({"intent": "show"})])
    graph = build_graph(llm_json, FakeLLM(["x"]), settings)
    state = run_turn(graph, "montre", NOW)
    assert len(llm_json.calls) == 2 and "0 tâche(s)" in state["reply"]


def test_past_date_triggers_a_retry_with_a_useful_message(settings):
    past = {"intent": "add_tasks", "tasks": [{"title": "Rapport", "due": "2026-12-15"}]}
    good = {"intent": "add_tasks", "tasks": [{"title": "Rapport", "due": "vendredi"}]}
    llm_json = FakeLLM([json.dumps(past), json.dumps(good)])
    graph = build_graph(llm_json, FakeLLM(["x"]), settings)
    state = run_turn(graph, "rapport vendredi", NOW)
    assert "passé" in llm_json.calls[1][-1][1]                           # le LLM est informé de son erreur
    assert "ven. 18/12" in state["reply"]


def test_two_invalid_answers_ask_to_rephrase(settings):
    llm_json = FakeLLM(["nope"])
    state = run_turn(build_graph(llm_json, FakeLLM(["x"]), settings), "?", NOW)
    assert len(llm_json.calls) == 2 and "reformuler" in state["reply"]


def test_unreachable_llm_gives_a_clear_message(settings):
    class Broken:
        def invoke(self, *args, **kwargs):
            raise ConnectionError("connection refused")
    state = run_turn(build_graph(Broken(), Broken(), settings), "salut", NOW)
    assert "Ollama" in state["reply"]


# ------------------------------------------------------------------ réponse rédigée par le LLM
def test_chat_uses_the_text_llm(ask):
    state = ask({"intent": "chat"}, text_reply="Bonjour ! Je gère vos tâches.")
    assert state["reply"] == "Bonjour ! Je gère vos tâches."


def test_llm_reply_with_invented_number_falls_back_to_facts(ask):
    state = ask(ADD_RAPPORT, text_reply="Il reste 42 heures libres !", llm_reply=True)
    assert "42" not in state["reply"] and "Planning calculé" in state["reply"]


def test_llm_reply_option_accepts_a_grounded_answer(ask):
    state = ask({"intent": "add_tasks", "tasks": [{"title": "Rapport", "due": "vendredi", "duration_h": 4}]},
                text_reply="Rapport ajouté pour le 18/12, 4 h au total.", llm_reply=True)
    assert state["reply"] == "Rapport ajouté pour le 18/12, 4 h au total."


def test_text_llm_failure_falls_back_to_facts(settings):
    class Broken:
        def invoke(self, *a, **k):
            raise RuntimeError("boom")
    graph = build_graph(FakeLLM([json.dumps({"intent": "chat"})]), Broken(), settings)
    assert run_turn(graph, "salut", NOW)["reply"]
