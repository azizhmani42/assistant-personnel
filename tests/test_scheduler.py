"""Tests de l'ordonnanceur déterministe (aucun LLM)."""
from collections import defaultdict
from datetime import date, datetime, time

import pytest

from assistant.scheduler import (MAX_SESSION, MIN_SESSION, Prefs, Task, _schedule, build_plan,
                                 choose_chunk, priority_score)

NOW = datetime(2026, 12, 16, 10, 0)            # mercredi
D = lambda day: date(2026, 12, day)             # noqa: E731


def total_placed(result):
    placed = defaultdict(int)
    for s in result.sessions:
        placed[s.task_id] += s.minutes
    return placed


# ------------------------------------------------------------------ priorité
def test_urgent_task_has_higher_score_than_distant_one():
    urgent = Task(1, "A", D(17), 1, 2)
    distant = Task(2, "B", D(30), 1, 2)
    assert priority_score(urgent, NOW.date()) > priority_score(distant, NOW.date())


def test_importance_raises_score_and_no_due_date_means_no_urgency():
    assert priority_score(Task(1, "A", None, 1, 3), NOW.date()) == 3
    assert priority_score(Task(1, "A", None, 1, 1), NOW.date()) == 1


# ------------------------------------------------------------------ découpage en sessions
@pytest.mark.parametrize("remaining", range(30, 600, 5))
def test_chunks_are_between_30_and_90_and_never_leave_a_tiny_rest(remaining):
    left = remaining
    while left > 0:
        chunk = choose_chunk(left, 10_000)
        assert MIN_SESSION <= chunk <= MAX_SESSION
        left -= chunk
    assert left == 0


def test_short_task_gets_a_single_short_session():
    result = build_plan([Task(1, "Mail", None, 0.25, 2)], Prefs(), NOW)
    assert [s.minutes for s in result.sessions] == [15]


# ------------------------------------------------------------------ invariants du planning
@pytest.fixture
def busy_plan():
    tasks = [Task(1, "Rapport", D(18), 4, 3), Task(2, "Réviser IoT", D(22), 6, 3),
             Task(3, "Cloud", D(20), 3, 2), Task(4, "Lecture", None, 3, 1),
             Task(5, "Projet", D(24), 10, 2)]
    return tasks, build_plan(tasks, Prefs(), NOW)


def test_sessions_never_overlap(busy_plan):
    _, result = busy_plan
    for a, b in zip(result.sessions, result.sessions[1:]):
        assert a.end <= b.start


def test_sessions_are_30_to_90_minutes(busy_plan):
    _, result = busy_plan
    assert all(MIN_SESSION <= s.minutes <= MAX_SESSION for s in result.sessions)


def test_nothing_is_planned_in_the_past(busy_plan):
    _, result = busy_plan
    assert all(s.start >= NOW for s in result.sessions)


def test_sessions_stay_inside_work_hours_and_skip_lunch(busy_plan):
    _, result = busy_plan
    for s in result.sessions:
        assert time(9, 0) <= s.start.time() and s.end.time() <= time(18, 0)
        assert not (s.start.time() < time(13, 30) and s.end.time() > time(12, 30))


def test_daily_maximum_is_respected(busy_plan):
    _, result = busy_plan
    per_day = defaultdict(int)
    for s in result.sessions:
        per_day[s.start.date()] += s.minutes
    assert max(per_day.values()) <= 6 * 60


def test_deadlines_are_respected_when_feasible(busy_plan):
    tasks, result = busy_plan
    assert result.shortages == []
    due = {t.id: t.due for t in tasks}
    for s in result.sessions:
        assert due[s.task_id] is None or s.start.date() <= due[s.task_id]


def test_all_requested_time_is_placed_or_reported_missing(busy_plan):
    tasks, result = busy_plan
    placed = total_placed(result)
    for t in tasks:
        assert placed[t.id] == round(t.duration_h * 60)


def test_late_evening_starts_the_next_day():
    result = build_plan([Task(1, "X", None, 1, 2)], Prefs(), datetime(2026, 12, 16, 19, 30))
    assert result.sessions[0].start == datetime(2026, 12, 17, 9, 0)


# ------------------------------------------------------------------ préférences
def test_custom_hours_and_daily_max():
    prefs = Prefs(work_start=time(14, 0), work_end=time(18, 0), max_hours_per_day=2,
                  lunch_start=None, lunch_end=None)
    result = build_plan([Task(1, "X", None, 5, 2)], prefs, NOW)
    per_day = defaultdict(int)
    for s in result.sessions:
        assert s.start.time() >= time(14, 0) and s.end.time() <= time(18, 0)
        per_day[s.start.date()] += s.minutes
    assert max(per_day.values()) <= 120 and sum(per_day.values()) == 300


# ------------------------------------------------------------------ surcharge
def test_overload_is_detected_with_missing_hours():
    # mercredi 10h : 6 h aujourd'hui + 6 h jeudi = 12 h disponibles avant jeudi soir
    result = build_plan([Task(1, "Gros rapport", D(17), 14, 3)], Prefs(), NOW)
    assert len(result.shortages) == 1
    assert result.shortages[0].missing_h == 2.0
    assert total_placed(result)[1] == 12 * 60


def test_overdue_task_is_planned_today_as_far_as_possible():
    result = build_plan([Task(1, "En retard", D(10), 2, 3)], Prefs(), NOW)
    assert result.shortages == []
    assert all(s.start.date() == NOW.date() for s in result.sessions)


def test_deadline_first_order_avoids_a_false_overload():
    """Important mais lointain (A) ne doit pas voler la place d'une tâche plus proche (B)."""
    a = Task(1, "A importante, échéance samedi", D(19), 12, 3)     # score 3 + 1   = 4
    b = Task(2, "B moins importante, échéance vendredi", D(18), 12, 2)  # score 2 + 1.33 = 3.33
    result = build_plan([a, b], Prefs(), NOW)
    assert result.shortages == []
    last_b = max(s.start.date() for s in result.sessions if s.task_id == 2)
    assert last_b <= D(18)


def test_postponement_suggestions_point_to_other_tasks():
    tasks = [Task(1, "Urgent", D(17), 14, 3), Task(2, "Petit", D(17), 3, 1)]
    result = build_plan(tasks, Prefs(), NOW)
    assert result.shortages
    for sh in result.shortages:
        assert all(title != sh.title for title, _ in sh.postpone)


def test_no_tasks_gives_empty_plan():
    result = build_plan([], Prefs(), NOW)
    assert result.sessions == [] and result.shortages == []


# ------------------------------------------------------------------ répartition du travail
def test_work_is_spread_over_the_days_before_the_deadline():
    """Jeudi soir, rapport de 4 h pour lundi : vendredi, samedi et dimanche, lundi reste une marge."""
    now = datetime(2026, 12, 17, 20, 0)
    result = build_plan([Task(1, "Rapport", D(21), 4, 3)], Prefs(), now)
    days = defaultdict(int)
    for s in result.sessions:
        days[s.start.date()] += s.minutes
    assert result.shortages == []
    assert dict(days) == {D(18): 90, D(19): 90, D(20): 60}


def test_deadline_day_is_used_when_spreading_is_not_enough():
    result = build_plan([Task(1, "Gros rapport", D(17), 12, 3)], Prefs(), NOW)    # mercredi 10h -> jeudi
    assert result.shortages == []
    assert {s.start.date() for s in result.sessions} == {D(16), D(17)}
    assert total_placed(result)[1] == 12 * 60


def test_spreading_never_creates_a_false_overload():
    tasks = [Task(1, "Gros rapport", D(17), 14, 3), Task(2, "Lecture", None, 3, 1),
             Task(3, "Projet", D(30), 4, 2), Task(4, "Exam", D(17), 1, 3)]
    chosen = build_plan(tasks, Prefs(), NOW)
    today = NOW.date()
    compact = min(
        sum(sh.missing_h for sh in _schedule(sorted(tasks, key=key), Prefs(), NOW, spread=False).shortages)
        for key in (lambda t: (-priority_score(t, today), t.due or date.max, t.id),
                    lambda t: (t.due or date.max, -priority_score(t, today), t.id)))
    assert sum(sh.missing_h for sh in chosen.shortages) <= compact
