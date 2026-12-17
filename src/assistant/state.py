"""Modèles Pydantic (sortie validée du LLM) et état typé du graphe LangGraph."""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Literal, Optional, TypedDict

from pydantic import BaseModel, Field, ValidationInfo, field_validator

from .dates import resolve_date

Intent = Literal[
    "add_tasks", "plan", "show", "complete", "postpone", "set_preferences", "chat"
]


def _empty_to_none(value: Any) -> Any:
    """Les petits modèles écrivent parfois "" ou "null" au lieu de null."""
    if isinstance(value, str) and value.strip().lower() in ("", "null", "none"):
        return None
    return value


def _to_date(value: Any, info: ValidationInfo) -> Any:
    """Texte -> date (« vendredi » ou 2026-12-18). Une date passée est refusée (le LLM s'est trompé)."""
    value = _empty_to_none(value)
    if not isinstance(value, str):
        return value
    today = (info.context or {}).get("today") or date.today()
    resolved = resolve_date(value, today)
    if resolved is None:
        raise ValueError(f"date non reconnue : {value!r}")
    if resolved < today:
        raise ValueError(f"date dans le passé : {resolved.isoformat()} (aujourd'hui : {today.isoformat()})")
    return resolved


class TaskIn(BaseModel):
    """Une tâche extraite du message (les champs manquants seront complétés par du code)."""

    title: str
    due: Optional[date] = None            # échéance : date ou texte (« vendredi ») converti en date
    duration_h: Optional[float] = None    # durée estimée en heures
    importance: Optional[int] = None      # 1 (basse) à 3 (haute)

    @field_validator("title")
    @classmethod
    def _title_not_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("titre vide")
        return v

    @field_validator("due", mode="before")
    @classmethod
    def _due_to_date(cls, v: Any, info: ValidationInfo) -> Any:
        return _to_date(v, info)

    @field_validator("duration_h", "importance", mode="before")
    @classmethod
    def _none_values(cls, v: Any) -> Any:
        return _empty_to_none(v)

    @field_validator("duration_h")
    @classmethod
    def _duration_ok(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        if v <= 0 or v > 100:
            raise ValueError("durée invalide")
        return round(v * 4) / 4           # arrondi au quart d'heure

    @field_validator("importance")
    @classmethod
    def _clamp_importance(cls, v: Optional[int]) -> Optional[int]:
        return None if v is None else min(3, max(1, v))


class Understanding(BaseModel):
    """Ce que le LLM doit produire : une intention + des données."""

    intent: Intent = "chat"
    tasks: list[TaskIn] = Field(default_factory=list)
    target: Optional[str] = None          # titre de la tâche visée (complete / postpone)
    new_due: Optional[date] = None        # nouvelle échéance (postpone)
    work_start: Optional[str] = None      # "HH:MM" (set_preferences)
    work_end: Optional[str] = None
    max_hours_per_day: Optional[float] = None

    @field_validator("intent", mode="before")
    @classmethod
    def _intent_lower(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v

    @field_validator("tasks", mode="before")
    @classmethod
    def _tasks_none(cls, v: Any) -> Any:
        return [] if v is None else v

    @field_validator("new_due", mode="before")
    @classmethod
    def _new_due_to_date(cls, v: Any, info: ValidationInfo) -> Any:
        return _to_date(v, info)

    @field_validator("target", "work_start", "work_end", "max_hours_per_day", mode="before")
    @classmethod
    def _none_values(cls, v: Any) -> Any:
        return _empty_to_none(v)

    @field_validator("work_start", "work_end")
    @classmethod
    def _hhmm(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not re.fullmatch(r"\d{1,2}:\d{2}", v.strip()):
            raise ValueError("heure attendue au format HH:MM")
        return v.strip() if v else v


class AgentState(TypedDict, total=False):
    """État partagé entre les nœuds du graphe."""

    message: str                  # message de l'utilisateur
    now: str                      # date/heure ISO injectée (testable, pas de datetime.now() caché)
    understanding: Understanding  # sortie validée de understand_node
    facts: str                    # résumé court des résultats réels des outils (pour le LLM)
    details: str                  # texte complet (tâches / planning) affiché tel quel
    direct_reply: str             # réponse toute prête : on saute le LLM (erreur, fonction absente)
    reply: str                    # réponse finale en français
