"""Ordonnanceur déterministe : aucun LLM ici, uniquement du calcul.

Principe :
  1. chaque tâche reçoit un score = importance (1-3) + urgence (0 à 4, plus l'échéance est proche, plus c'est haut) ;
  2. on traite les tâches de la plus prioritaire à la moins prioritaire ;
  3. chaque tâche est découpée en sessions de 30 à 90 min, RÉPARTIES sur les jours disponibles avant son
     échéance (le jour de l'échéance sert de marge) ; si cela ne suffit pas, on remplit les créneaux libres (heures de travail, pause déjeuner, pauses entre sessions, durée max par jour) ;
  4. ce qui ne rentre pas est signalé (« il manque X h ») avec des suggestions de tâches à décaler.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Optional

MIN_SESSION = 30        # minutes
MAX_SESSION = 90        # minutes
URGENCY_WEIGHT = 4.0    # urgence = 4 le jour de l'échéance, 2 la veille, 1.3 à J-2, ...
NO_DUE_WINDOW = 14      # une tâche sans échéance est planifiée dans les 14 prochains jours
SPREAD_MAX_DAYS = 5     # une tâche est répartie sur 5 jours au plus (le jour de l'échéance reste une marge)


# ---------------------------------------------------------------- types
@dataclass
class Task:
    id: int
    title: str
    due: Optional[date]
    duration_h: float
    importance: int


@dataclass
class Prefs:
    work_start: time = time(9, 0)
    work_end: time = time(18, 0)
    max_hours_per_day: float = 6.0
    break_min: int = 10
    lunch_start: Optional[time] = time(12, 30)
    lunch_end: Optional[time] = time(13, 30)
    horizon_days: int = 30


@dataclass
class Session:
    task_id: int
    title: str
    start: datetime
    end: datetime

    @property
    def minutes(self) -> int:
        return int((self.end - self.start).total_seconds() // 60)


@dataclass
class Shortage:
    """Une tâche qui ne tient pas entièrement avant son échéance."""
    task_id: int
    title: str
    due: Optional[date]
    missing_h: float
    postpone: list[tuple[str, float]] = field(default_factory=list)   # (titre, heures libérées)


@dataclass
class PlanResult:
    sessions: list[Session]
    shortages: list[Shortage]


# ---------------------------------------------------------------- priorité
def urgency(task: Task, today: date) -> float:
    if task.due is None:
        return 0.0
    days_left = max((task.due - today).days, 0)      # échéance dépassée = comme aujourd'hui
    return URGENCY_WEIGHT / (1 + days_left)


def priority_score(task: Task, today: date) -> float:
    return task.importance + urgency(task, today)


# ---------------------------------------------------------------- créneaux d'une journée
class _Day:
    """Créneaux libres d'une journée + minutes de travail encore autorisées."""

    def __init__(self, day: date, prefs: Prefs, now: datetime):
        start = datetime.combine(day, prefs.work_start)
        end = datetime.combine(day, prefs.work_end)
        if day == now.date():
            start = max(start, _ceil_5(now))          # on ne planifie pas dans le passé
        self.free: list[tuple[datetime, datetime]] = []
        if prefs.lunch_start and prefs.lunch_end:
            ls = datetime.combine(day, prefs.lunch_start)
            le = datetime.combine(day, prefs.lunch_end)
            parts = [(start, min(end, ls)), (max(start, le), end)]
        else:
            parts = [(start, end)]
        self.free = [(a, b) for a, b in parts if a < b]
        self.cap = int(prefs.max_hours_per_day * 60)


def _ceil_5(dt: datetime) -> datetime:
    """Arrondit à la prochaine tranche de 5 minutes."""
    dt = dt.replace(second=0, microsecond=0)
    return dt + timedelta(minutes=(-dt.minute) % 5)


def _minutes(a: datetime, b: datetime) -> int:
    return int((b - a).total_seconds() // 60)


# ---------------------------------------------------------------- découpage en sessions
def choose_chunk(remaining: int, avail: int) -> int:
    """Durée de la prochaine session (30-90 min) dans un créneau de `avail` minutes.

    Renvoie 0 si rien de correct ne tient. On évite de laisser un reste < 30 min.
    """
    if remaining < MIN_SESSION:                       # tâche très courte : une seule session
        return remaining if avail >= remaining else 0
    chunk = min(MAX_SESSION, remaining, avail)
    if chunk < MIN_SESSION:
        return 0
    left = remaining - chunk
    if 0 < left < MIN_SESSION:                        # on raccourcit pour laisser 30 min
        chunk -= MIN_SESSION - left
        if chunk < MIN_SESSION:
            return 0
    return chunk


def _find_slot(day: _Day, remaining: int, limit: Optional[int] = None) -> Optional[tuple[int, int]]:
    """Cherche (index du créneau, durée). 1er passage : taille idéale ; 2e : n'importe quelle taille valide.

    `limit` = minutes maximum pour cette tâche ce jour-là (None = pas de limite).
    """
    big = 10**6 if limit is None else limit
    ideal = choose_chunk(remaining, big)
    for strict in (True, False):
        for i, (a, b) in enumerate(day.free):
            chunk = choose_chunk(remaining, min(_minutes(a, b), day.cap, big))
            if chunk and (chunk == ideal or not strict):
                return i, chunk
    return None


def _place_task(task: Task, total_min: int, days: list[_Day], prefs: Prefs,
                spread: bool = True) -> tuple[list[Session], int]:
    """Place les sessions d'une tâche dans les jours donnés. Renvoie (sessions, minutes non placées).

    spread=True : phase A, le travail est réparti à parts égales sur les jours avant l'échéance
    (le jour de l'échéance est gardé comme marge) ; phase B, ce qui reste est placé partout où
    c'est possible. spread=False : on remplit directement les premiers créneaux libres.
    """
    remaining = total_min
    sessions: list[Session] = []

    def fill(day: _Day, limit: Optional[int]) -> None:
        nonlocal remaining
        used = 0
        while remaining > 0:
            left = None if limit is None else limit - used
            if left is not None and left < MIN_SESSION <= remaining:
                return
            found = _find_slot(day, remaining, left)
            if found is None:
                return
            i, chunk = found
            a, b = day.free[i]
            end = a + timedelta(minutes=chunk)
            sessions.append(Session(task.id, task.title, a, end))
            next_start = end + timedelta(minutes=prefs.break_min)
            day.free[i:i + 1] = [(next_start, b)] if next_start < b else []
            day.cap -= chunk
            remaining -= chunk
            used += chunk

    # jours avant l'échéance qui ont encore des créneaux libres (le jour de l'échéance reste une marge)
    window = [d for d in days[:-1] if d.free][:SPREAD_MAX_DAYS]
    if spread and window:
        per_day = -(-total_min // len(window))                 # part égale par jour (arrondi au-dessus)
        per_day = max(-(-per_day // 30) * 30, min(60, total_min))   # multiple de 30 min, au moins 1 h
        for day in window:
            fill(day, per_day)
    for day in days:                                           # phase B : tout le reste, sans limite
        if remaining <= 0:
            break
        fill(day, None)
    return sessions, remaining


# ---------------------------------------------------------------- planning complet
def _schedule(ordered: list[Task], prefs: Prefs, now: datetime, spread: bool = True) -> PlanResult:
    """Place les tâches dans l'ordre donné, chacune dans les premiers créneaux libres avant son échéance."""
    today = now.date()
    horizon_end = today + timedelta(days=prefs.horizon_days)
    days = {today + timedelta(i): _Day(today + timedelta(i), prefs, now)
            for i in range(prefs.horizon_days + 1)}
    sessions: list[Session] = []
    shortages: list[Shortage] = []
    for task in ordered:
        last_day = task.due if task.due else today + timedelta(days=NO_DUE_WINDOW)
        last_day = min(max(last_day, today), horizon_end)
        usable = [days[today + timedelta(i)] for i in range((last_day - today).days + 1)]
        placed, missing = _place_task(task, int(round(task.duration_h * 60)), usable, prefs, spread)
        sessions += placed
        if missing > 0:
            shortages.append(Shortage(task.id, task.title, task.due, round(missing / 60, 2)))
    sessions.sort(key=lambda s: s.start)
    return PlanResult(sessions, shortages)


def build_plan(tasks: list[Task], prefs: Prefs, now: datetime) -> PlanResult:
    """Calcule le planning de toutes les tâches données (celles à faire).

    Quatre variantes sont essayées, dans cet ordre :
      1. travail réparti sur plusieurs jours, tâches triées par score de priorité ;
      2. travail réparti, tâches triées par échéance (évite qu'une tâche importante mais lointaine
         prenne la place d'une tâche plus proche) ;
      3. et 4. mêmes ordres en remplissant directement les premiers créneaux (plus compact).
    On garde la première qui place tout ; sinon celle qui laisse le moins de travail non placé.
    Une surcharge signalée est donc réelle : le plus compact des plannings n'y arrivait pas non plus.
    """
    today = now.date()
    by_priority = sorted(tasks, key=lambda t: (-priority_score(t, today), t.due or date.max, t.id))
    by_deadline = sorted(tasks, key=lambda t: (t.due or date.max, -priority_score(t, today), t.id))

    best: Optional[PlanResult] = None
    for spread in (True, False):
        for order in (by_priority, by_deadline):
            result = _schedule(order, prefs, now, spread)
            if best is None or sum(x.missing_h for x in result.shortages) < sum(x.missing_h for x in best.shortages):
                best = result
            if not best.shortages:
                break
        if not best.shortages:
            break
    assert best is not None

    by_id = {t.id: t for t in tasks}
    for sh in best.shortages:
        sh.postpone = suggest_postponements(sh, best.sessions, by_id, today)
    return best


def suggest_postponements(shortage: Shortage, sessions: list[Session],
                          tasks_by_id: dict[int, Task], today: date) -> list[tuple[str, float]]:
    """Quelles tâches décaler pour libérer assez de temps avant l'échéance de la tâche en manque ?

    On regarde les autres tâches qui occupent des créneaux avant cette échéance.
    Celles dont l'échéance est plus lointaine (ou absente) passent en premier : les décaler ne leur
    fait rien rater. Ensuite, les moins importantes.
    """
    limit = shortage.due or (today + timedelta(days=NO_DUE_WINDOW))
    minutes: dict[int, int] = defaultdict(int)
    for s in sessions:
        if s.task_id != shortage.task_id and s.start.date() <= limit:
            minutes[s.task_id] += s.minutes

    def sort_key(tid: int):
        t = tasks_by_id[tid]
        safe = t.due is None or t.due > limit
        return (0 if safe else 1, t.importance, -(t.due or date.max).toordinal())

    needed = shortage.missing_h * 60
    freed = 0.0
    result: list[tuple[str, float]] = []
    for tid in sorted(minutes, key=sort_key):
        result.append((tasks_by_id[tid].title, round(minutes[tid] / 60, 2)))
        freed += minutes[tid]
        if freed >= needed:
            break
    return result
