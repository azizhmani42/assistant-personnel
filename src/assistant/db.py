"""Stockage SQLite (un simple fichier) : tâches, sessions planifiées, préférences."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterator, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT    NOT NULL,
    due         TEXT,                          -- AAAA-MM-JJ ou NULL
    duration_h  REAL    NOT NULL,
    importance  INTEGER NOT NULL,              -- 1 à 3
    status      TEXT    NOT NULL DEFAULT 'todo',   -- 'todo' ou 'done'
    created_at  TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (          -- le dernier planning calculé
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id  INTEGER NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    start    TEXT    NOT NULL,
    end      TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS preferences (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS alerts (            -- alertes de surcharge du dernier planning
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    text  TEXT NOT NULL
);
"""


@contextmanager
def connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Ouvre la base (la crée si besoin), valide la transaction puis ferme."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------- tâches
def _task_row(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "title": row["title"],
        "due": date.fromisoformat(row["due"]) if row["due"] else None,
        "duration_h": row["duration_h"],
        "importance": row["importance"],
        "status": row["status"],
    }


def add_or_update_task(db_path: Path, title: str, due: Optional[date],
                       duration_h: float, importance: int, now: datetime) -> tuple[int, bool]:
    """Ajoute une tâche. Si une tâche à faire porte déjà ce titre, on la met à jour.

    Renvoie (id, créée?) : créée? vaut False en cas de mise à jour.
    """
    due_s = due.isoformat() if due else None
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT id FROM tasks WHERE lower(title) = lower(?) AND status = 'todo'", (title,)
        ).fetchone()
        if row:
            conn.execute(
                "UPDATE tasks SET due = ?, duration_h = ?, importance = ? WHERE id = ?",
                (due_s, duration_h, importance, row["id"]),
            )
            return row["id"], False
        cur = conn.execute(
            "INSERT INTO tasks (title, due, duration_h, importance, created_at) VALUES (?,?,?,?,?)",
            (title, due_s, duration_h, importance, now.isoformat(timespec="seconds")),
        )
        return int(cur.lastrowid), True


def list_tasks(db_path: Path, status: Optional[str] = None) -> list[dict]:
    """Liste des tâches (filtrées par statut si demandé), triées par échéance puis id."""
    sql = "SELECT * FROM tasks"
    params: tuple = ()
    if status:
        sql += " WHERE status = ?"
        params = (status,)
    sql += " ORDER BY due IS NULL, due, id"
    with connect(db_path) as conn:
        return [_task_row(r) for r in conn.execute(sql, params)]


def set_status(db_path: Path, task_id: int, status: str) -> None:
    with connect(db_path) as conn:
        conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, task_id))


def update_due(db_path: Path, task_id: int, due: Optional[date]) -> None:
    with connect(db_path) as conn:
        conn.execute("UPDATE tasks SET due = ? WHERE id = ?",
                     (due.isoformat() if due else None, task_id))


# ---------------------------------------------------------------- planning
def save_plan(db_path: Path, sessions: list[tuple[int, str, str]],
              alerts: Optional[list[str]] = None) -> None:
    """Remplace le planning stocké (et ses alertes de surcharge).

    sessions = [(task_id, début ISO, fin ISO), ...] ; alerts = phrases de surcharge.
    """
    with connect(db_path) as conn:
        conn.execute("DELETE FROM sessions")
        conn.executemany("INSERT INTO sessions (task_id, start, end) VALUES (?,?,?)", sessions)
        conn.execute("DELETE FROM alerts")
        conn.executemany("INSERT INTO alerts (text) VALUES (?)", [(a,) for a in alerts or []])


def load_alerts(db_path: Path) -> list[str]:
    """Alertes de surcharge du dernier planning calculé."""
    with connect(db_path) as conn:
        return [r["text"] for r in conn.execute("SELECT text FROM alerts ORDER BY id")]


def load_plan(db_path: Path) -> list[dict]:
    """Sessions stockées, triées par début, avec le titre de leur tâche."""
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT s.task_id, t.title, s.start, s.end FROM sessions s "
            "JOIN tasks t ON t.id = s.task_id ORDER BY s.start"
        ).fetchall()
    return [
        {"task_id": r["task_id"], "title": r["title"],
         "start": datetime.fromisoformat(r["start"]), "end": datetime.fromisoformat(r["end"])}
        for r in rows
    ]


# ---------------------------------------------------------------- préférences
def get_preferences(db_path: Path) -> dict[str, str]:
    with connect(db_path) as conn:
        return {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM preferences")}


def set_preference(db_path: Path, key: str, value: str) -> None:
    with connect(db_path) as conn:
        conn.execute("INSERT OR REPLACE INTO preferences (key, value) VALUES (?, ?)", (key, value))


# ---------------------------------------------------------------- remise à zéro
def reset_all(db_path: Path) -> None:
    """Efface toutes les données (tâches, planning, préférences)."""
    with connect(db_path) as conn:
        conn.executescript(
            "DELETE FROM sessions; DELETE FROM alerts; DELETE FROM tasks; DELETE FROM preferences; "
            "DELETE FROM sqlite_sequence;"
        )


# ---------------------------------------------------------------- scénario d'exemple
def import_scenario(db_path: Path, json_path: Path, now: datetime) -> int:
    """Charge un scénario JSON. Les échéances sont relatives à aujourd'hui (due_in_days),
    donc le scénario reste valable quel que soit le jour. Renvoie le nombre de tâches."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    for key, value in data.get("preferences", {}).items():
        set_preference(db_path, key, str(value))
    count = 0
    for t in data["tasks"]:
        days = t.get("due_in_days")
        due = now.date() + timedelta(days=days) if days is not None else None
        add_or_update_task(db_path, t["title"], due, t["duration_h"], t["importance"], now)
        count += 1
    return count
