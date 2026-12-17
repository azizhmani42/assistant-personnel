"""Validation Pydantic de la sortie du LLM : tolérante sur la forme, stricte sur le fond."""
from datetime import date

import pytest
from pydantic import ValidationError

from assistant.nodes import parse_understanding

TODAY = date(2026, 12, 16)


def test_json_inside_markdown_fence_is_accepted():
    u = parse_understanding('```json\n{"intent": "show"}\n```', TODAY)
    assert u.intent == "show"


def test_sloppy_values_from_small_models_are_cleaned():
    u = parse_understanding('{"intent": "ADD_TASKS", "tasks": [{"title": " TP ", "due": "null", '
                            '"duration_h": "", "importance": 5}], "new_due": ""}', TODAY)
    task = u.tasks[0]
    assert u.intent == "add_tasks"
    assert (task.title, task.due, task.duration_h, task.importance) == ("TP", None, None, 3)


def test_due_text_is_converted_to_date():
    u = parse_understanding('{"intent": "add_tasks", "tasks": [{"title": "A", "due": "vendredi"}]}', TODAY)
    assert u.tasks[0].due == date(2026, 12, 18)


def test_past_date_is_rejected():
    with pytest.raises(ValidationError, match="passé"):
        parse_understanding('{"intent": "add_tasks", "tasks": [{"title": "A", "due": "2026-12-15"}]}', TODAY)


@pytest.mark.parametrize("raw", ["pas de json", '{"intent": "danser"}',
                                 '{"intent": "add_tasks", "tasks": [{"title": ""}]}',
                                 '{"intent": "add_tasks", "tasks": [{"title": "A", "duration_h": -2}]}',
                                 '{"intent": "set_preferences", "work_start": "tard"}'])
def test_invalid_outputs_raise(raw):
    with pytest.raises(ValueError):
        parse_understanding(raw, TODAY)


def test_duration_rounded_to_quarter_hour():
    u = parse_understanding('{"intent": "add_tasks", "tasks": [{"title": "A", "duration_h": 1.9}]}', TODAY)
    assert u.tasks[0].duration_h == 2.0
