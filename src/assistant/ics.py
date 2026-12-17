"""Export du planning au format iCalendar (.ics), lisible par Google Agenda et Outlook."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from .scheduler import Session


def _escape(text: str) -> str:
    """Échappement imposé par la norme iCalendar (RFC 5545)."""
    return (text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,")
                .replace("\r", "").replace("\n", "\\n"))


def _fold(line: str) -> str:
    """Une ligne ne dépasse pas 75 octets : on coupe et on continue avec un espace."""
    raw = line.encode("utf-8")
    if len(raw) <= 75:
        return line
    parts, current = [], b""
    for char in line:
        encoded = char.encode("utf-8")
        limit = 75 if not parts else 74                  # la ligne de suite commence par un espace
        if len(current) + len(encoded) > limit:
            parts.append(current)
            current = b""
        current += encoded
    parts.append(current)
    return "\r\n ".join(p.decode("utf-8") for p in parts)


def build_ics(sessions: list[Session], descriptions: Optional[dict[int, str]] = None) -> str:
    """Construit le texte du fichier .ics (un événement par session de travail).

    Les heures sont « flottantes » (sans fuseau) : l'agenda les lit dans le fuseau de l'utilisateur.
    """
    stamp = datetime.now(timezone.utc)                   # DTSTAMP doit être en UTC (suffixe Z)
    descriptions = descriptions or {}
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Assistant personnel intelligent//FR",
             "CALSCALE:GREGORIAN", "METHOD:PUBLISH"]
    for s in sorted(sessions, key=lambda x: x.start):
        lines += [
            "BEGIN:VEVENT",
            f"UID:task{s.task_id}-{s.start:%Y%m%dT%H%M}@assistant-personnel",
            f"DTSTAMP:{stamp:%Y%m%dT%H%M%SZ}",
            f"DTSTART:{s.start:%Y%m%dT%H%M%S}",
            f"DTEND:{s.end:%Y%m%dT%H%M%S}",
            f"SUMMARY:{_escape(s.title)}",
        ]
        if descriptions.get(s.task_id):
            lines.append(f"DESCRIPTION:{_escape(descriptions[s.task_id])}")
        lines.append("END:VEVENT")
    lines.append("END:VCALENDAR")
    return "\r\n".join(_fold(line) for line in lines) + "\r\n"
