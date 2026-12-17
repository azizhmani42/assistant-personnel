"""Export .ics et couche SQLite."""
from datetime import datetime

import pytest

from assistant import db
from assistant.config import SAMPLE_SCENARIO
from assistant.ics import build_ics
from assistant.scheduler import Session

NOW = datetime(2026, 12, 16, 10, 0)
SESSIONS = [
    Session(1, "Rapport; IoT, très long titre pour vérifier le pliage des lignes à 75 octets éàù",
            datetime(2026, 12, 16, 13, 30), datetime(2026, 12, 16, 15, 0)),
    Session(2, "TP réseau", datetime(2026, 12, 17, 9, 0), datetime(2026, 12, 17, 10, 30)),
]


def test_ics_structure_and_formatting():
    text = build_ics(SESSIONS, {1: "Échéance : ven. 18/12"})
    lines = text.split("\r\n")
    assert lines[0] == "BEGIN:VCALENDAR" and lines[-2] == "END:VCALENDAR" and lines[-1] == ""
    assert text.count("BEGIN:VEVENT") == text.count("END:VEVENT") == 2
    assert "DTSTART:20261216T133000" in text and "DTEND:20261216T150000" in text
    assert all(len(line.encode("utf-8")) <= 75 for line in lines)       # lignes pliées
    assert "Rapport\\; IoT\\," in text                                  # ; et , échappés


def test_ics_is_readable_by_an_independent_parser():
    icalendar = pytest.importorskip("icalendar")
    events = list(icalendar.Calendar.from_ical(build_ics(SESSIONS)).walk("VEVENT"))
    assert len(events) == 2
    assert str(events[0]["SUMMARY"]).startswith("Rapport; IoT, très long")
    assert events[1]["DTSTART"].dt == datetime(2026, 12, 17, 9, 0)


def test_empty_plan_gives_valid_empty_calendar():
    assert build_ics([]).count("VEVENT") == 0


def test_scenario_import_uses_dates_relative_to_today(tmp_path):
    path = tmp_path / "s.db"
    assert db.import_scenario(path, SAMPLE_SCENARIO, NOW) == 11
    tasks = db.list_tasks(path)
    assert min(t["due"] for t in tasks) == NOW.date().replace(day=17)
    assert db.get_preferences(path)["max_hours_per_day"] == "6"


def test_reset_all_clears_everything(tmp_path):
    path = tmp_path / "s.db"
    db.import_scenario(path, SAMPLE_SCENARIO, NOW)
    db.save_plan(path, [], ["alerte"])
    db.reset_all(path)
    assert db.list_tasks(path) == [] and db.load_plan(path) == []
    assert db.get_preferences(path) == {} and db.load_alerts(path) == []
