"""Nœuds du graphe.

- understand : LLM -> JSON validé (intention + données)
- add_tasks / plan / show / not_ready : outils en Python pur (aucun LLM)
- respond : LLM -> réponse courte, écrite à partir des résultats réels des outils
"""
from __future__ import annotations

import difflib
import re
from datetime import date, datetime
from typing import Any

from pydantic import ValidationError

from . import db, prompts, scheduler
from .config import Settings, parse_hhmm
from .dates import plain
from .importance import adjust_importance
from .state import AgentState, Understanding

JOURS_ABR = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."]


# ---------------------------------------------------------------- petits formatteurs
def fr_day(d: date) -> str:
    """16/12/2026 -> 'mer. 16/12'."""
    return f"{JOURS_ABR[d.weekday()]} {d:%d/%m}"


def fmt_minutes(minutes: int) -> str:
    """90 -> '1 h 30', 120 -> '2 h', 45 -> '45 min'."""
    h, m = divmod(int(round(minutes)), 60)
    if h and m:
        return f"{h} h {m:02d}"
    return f"{h} h" if h else f"{m} min"


def fmt_hours(hours: float) -> str:
    return fmt_minutes(round(hours * 60))


def format_tasks(tasks: list[dict]) -> str:
    """Tableau texte des tâches."""
    if not tasks:
        return "Aucune tâche enregistrée."
    lines = [f"{'#':<3} {'Titre':<30} {'Échéance':<12} {'Durée':<8} {'Imp.':<5} Statut"]
    for t in tasks:
        due = fr_day(t["due"]) if t["due"] else "-"
        status = "à faire" if t["status"] == "todo" else "fait"
        lines.append(f"{t['id']:<3} {t['title'][:29]:<30} {due:<12} "
                     f"{fmt_hours(t['duration_h']):<8} {t['importance']:<5} {status}")
    return "\n".join(lines)


def format_plan(sessions: list[scheduler.Session]) -> str:
    """Planning regroupé par jour."""
    if not sessions:
        return "Aucune session planifiée."
    lines: list[str] = []
    current: date | None = None
    for s in sorted(sessions, key=lambda s: s.start):
        if s.start.date() != current:
            current = s.start.date()
            lines.append(f"{fr_day(current)}")
        lines.append(f"  {s.start:%H:%M}-{s.end:%H:%M}  {s.title}  ({fmt_minutes(s.minutes)})")
    return "\n".join(lines)


def describe_shortage(sh: scheduler.Shortage) -> str:
    """Phrase de surcharge : combien d'heures manquent et quoi décaler."""
    when = f"avant le {fr_day(sh.due)}" if sh.due else "dans les prochains jours"
    text = (f"Impossible de tout finir {when} pour « {sh.title} » : "
            f"il manque {fmt_hours(sh.missing_h)}.")
    if sh.postpone:
        items = ", ".join(f"« {t} » (libère ~{fmt_hours(h)})" for t, h in sh.postpone)
        text += f" Vous pouvez décaler : {items}."
        if sum(h for _, h in sh.postpone) < sh.missing_h:
            text += " Ce ne sera pas suffisant : augmentez aussi la durée max par jour ou repoussez l'échéance."
    else:
        text += (" Rien à décaler automatiquement : augmentez la durée max par jour "
                 "ou repoussez l'échéance.")
    return text


def match_task(tasks: list[dict], query: str | None) -> tuple[dict | None, list[dict]]:
    """Retrouve la tâche visée par un texte (tolère accents, casse, mots manquants).

    Renvoie (tâche, []) si une seule correspond, (None, [candidats]) si c'est ambigu,
    (None, []) si rien ne correspond.
    """
    q = plain(query or "")
    if not q:
        return None, []
    scored = []
    for t in tasks:
        title = plain(t["title"])
        score = difflib.SequenceMatcher(None, q, title).ratio()
        if q in title or title in q:
            score = max(score, 0.9)
        scored.append((score, t))
    scored.sort(key=lambda x: -x[0])
    if not scored or scored[0][0] < 0.5:
        return None, []
    close = [t for score, t in scored if score >= scored[0][0] - 0.05]
    if len(close) > 1 and scored[0][0] < 0.99:
        return None, close                                    # ambigu : on demandera
    return scored[0][1], []


def fmt_prefs(prefs: scheduler.Prefs) -> str:
    return (f"travail de {prefs.work_start:%H:%M} à {prefs.work_end:%H:%M}, "
            f"{fmt_hours(prefs.max_hours_per_day)} max par jour")


def parse_understanding(raw: str, today: date | None = None) -> Understanding:
    """Extrait le JSON de la réponse du LLM et le valide avec Pydantic (ValueError si invalide).

    `today` sert à convertir « vendredi » en vraie date et à refuser les dates passées.
    """
    text = raw.strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("aucun objet JSON trouvé")
    return Understanding.model_validate_json(
        text[start:end + 1], context={"today": today or date.today()})


def _now(state: AgentState) -> datetime:
    return datetime.fromisoformat(state["now"]) if state.get("now") else datetime.now()


def _join(*parts: str | None) -> str:
    return "\n\n".join(p for p in parts if p)


# ---------------------------------------------------------------- les nœuds
class AssistantNodes:
    """Regroupe les nœuds ; reçoit les LLM (réels ou faux) et les réglages."""

    def __init__(self, llm_json: Any, llm_text: Any, settings: Settings):
        self.llm_json = llm_json      # LLM configuré pour sortir du JSON
        self.llm_text = llm_text      # LLM pour du texte libre
        self.settings = settings
        self.db_path = settings.db_path

    # -- préférences : réglages par défaut + ce qui est stocké en SQLite
    def _prefs(self) -> scheduler.Prefs:
        s, stored = self.settings, db.get_preferences(self.db_path)
        lunch = bool(s.lunch_start and s.lunch_end)
        return scheduler.Prefs(
            work_start=parse_hhmm(stored.get("work_start", s.work_start)),
            work_end=parse_hhmm(stored.get("work_end", s.work_end)),
            max_hours_per_day=float(stored.get("max_hours_per_day", s.max_hours_per_day)),
            break_min=s.break_min,
            lunch_start=parse_hhmm(s.lunch_start) if lunch else None,
            lunch_end=parse_hhmm(s.lunch_end) if lunch else None,
            horizon_days=s.horizon_days,
        )

    # 1) comprendre ---------------------------------------------------------
    def understand(self, state: AgentState) -> dict:
        today = _now(state).date()
        messages: list[tuple[str, str]] = [
            ("system", prompts.understand_system(today)),
            ("human", state["message"]),
        ]
        for _attempt in range(2):                                   # 1 essai + 1 nouvel essai
            try:
                raw = self.llm_json.invoke(messages).content
            except Exception as exc:                                # Ollama éteint, modèle absent...
                return {"direct_reply": (
                    f"Je n'arrive pas à joindre le modèle « {self.settings.ollama_model} » "
                    f"({str(exc)[:150]}). Ollama est-il lancé ? Le modèle est-il téléchargé ?")}
            try:
                return {"understanding": parse_understanding(raw, today)}
            except ValidationError as exc:                          # champ précis + raison
                err = exc.errors()[0]
                short = f"{'.'.join(str(x) for x in err['loc'])} : {err['msg']}"[:150]
            except ValueError as exc:
                short = str(exc)[:150]
            messages = messages + [
                ("ai", raw),
                ("human", f"Ton JSON est invalide ({short}). "
                          "Réponds uniquement avec un JSON valide, au format demandé."),
            ]
        return {"direct_reply": "Je n'ai pas bien compris votre demande. Pouvez-vous la reformuler ?"}

    # 2) outils (sans LLM) ----------------------------------------------------
    def add_tasks(self, state: AgentState) -> dict:
        now, s = _now(state), self.settings
        tasks = state["understanding"].tasks
        if not tasks:
            return {"facts": "Aucune tâche n'a été détectée dans le message."}
        facts = []
        for t in tasks:
            duration = t.duration_h if t.duration_h is not None else s.default_duration_h
            # l'importance vient du TEXTE de l'utilisateur ; le LLM n'est qu'un repli
            importance = adjust_importance(t.title, t.importance, state["message"])
            if importance is None:
                importance = 2
            _id, created = db.add_or_update_task(self.db_path, t.title, t.due, duration,
                                                 importance, now)
            due = fr_day(t.due) if t.due else "sans échéance"
            verb = "ajoutée" if created else "mise à jour"
            fact = f"Tâche {verb} : « {t.title} » ({due}, {fmt_hours(duration)}, importance {importance})."
            if t.due and t.due < now.date():
                fact += " ATTENTION : cette échéance est dans le passé."
            if t.duration_h is None:
                fact += f" Durée non précisée : {fmt_hours(duration)} par défaut."
            facts.append(fact)
        return {"facts": "\n".join(facts)}

    def _not_found(self, query: str | None, todo: list[dict], ambiguous: list[dict]) -> str:
        if ambiguous:
            names = ", ".join(f"« {t['title']} »" for t in ambiguous[:5])
            return f"Plusieurs tâches correspondent : {names}. Laquelle voulez-vous ?"
        if not todo:
            return "Vous n'avez aucune tâche à faire pour le moment."
        names = ", ".join(f"« {t['title']} »" for t in todo[:8])
        what = f"« {query} »" if query else "cette tâche"
        return f"Je ne trouve pas {what}. Tâches à faire : {names}."

    def complete(self, state: AgentState) -> dict:
        """Marque une tâche comme faite ; le graphe replanifie ensuite."""
        u = state["understanding"]
        todo = db.list_tasks(self.db_path, "todo")
        task, ambiguous = match_task(todo, u.target)
        if task is None:
            return {"direct_reply": self._not_found(u.target, todo, ambiguous)}
        db.set_status(self.db_path, task["id"], "done")
        return {"facts": f"Tâche terminée : « {task['title']} »."}

    def postpone(self, state: AgentState) -> dict:
        """Change l'échéance d'une tâche ; le graphe replanifie ensuite."""
        u = state["understanding"]
        todo = db.list_tasks(self.db_path, "todo")
        task, ambiguous = match_task(todo, u.target)
        if task is None:
            return {"direct_reply": self._not_found(u.target, todo, ambiguous)}
        if u.new_due is None:
            return {"direct_reply": f"Pour quelle date voulez-vous reporter « {task['title']} » ?"}
        db.update_due(self.db_path, task["id"], u.new_due)
        old = fr_day(task["due"]) if task["due"] else "sans échéance"
        return {"facts": f"Échéance de « {task['title']} » déplacée : {old} -> {fr_day(u.new_due)}."}

    def preferences(self, state: AgentState) -> dict:
        """Heures de travail et durée max par jour (stockées en SQLite) ; le graphe replanifie ensuite."""
        u = state["understanding"]
        cur = self._prefs()
        if u.work_start is None and u.work_end is None and u.max_hours_per_day is None:
            return {"direct_reply": (f"Préférences actuelles : {fmt_prefs(cur)}. Dites par exemple "
                                     "« je travaille de 10h à 17h, 4 h max par jour ».")}
        try:
            start = parse_hhmm(u.work_start) if u.work_start else cur.work_start
            end = parse_hhmm(u.work_end) if u.work_end else cur.work_end
        except ValueError:
            return {"direct_reply": "Je n'ai pas compris ces heures. Exemple : « de 9h à 18h »."}
        max_h = u.max_hours_per_day if u.max_hours_per_day is not None else cur.max_hours_per_day
        if end <= start:
            return {"direct_reply": "L'heure de fin doit être après l'heure de début."}
        if not 0.5 <= max_h <= 16:
            return {"direct_reply": "La durée max par jour doit être comprise entre 0,5 h et 16 h."}
        if u.work_start:
            db.set_preference(self.db_path, "work_start", f"{start:%H:%M}")
        if u.work_end:
            db.set_preference(self.db_path, "work_end", f"{end:%H:%M}")
        if u.max_hours_per_day is not None:
            db.set_preference(self.db_path, "max_hours_per_day", str(max_h))
        return {"facts": f"Préférences enregistrées : {fmt_prefs(self._prefs())}."}

    def plan(self, state: AgentState) -> dict:
        now = _now(state)
        tasks = [scheduler.Task(t["id"], t["title"], t["due"], t["duration_h"], t["importance"])
                 for t in db.list_tasks(self.db_path, "todo")]
        result = scheduler.build_plan(tasks, self._prefs(), now)
        db.save_plan(self.db_path, [(x.task_id, x.start.isoformat(), x.end.isoformat())
                                    for x in result.sessions],
                     [describe_shortage(sh) for sh in result.shortages])

        if not tasks:
            facts = "Aucune tâche à planifier pour le moment."
            details = None
        else:
            total = sum(x.minutes for x in result.sessions)
            first, last = result.sessions[0].start.date(), result.sessions[-1].start.date()
            span = f"le {fr_day(first)}" if first == last else f"du {fr_day(first)} au {fr_day(last)}"
            n = len(result.sessions)
            facts = (f"Planning calculé : {n} session{'s' if n > 1 else ''}, {fmt_minutes(total)} au total, "
                     f"{span}." if result.sessions else
                     "Aucune session n'a pu être placée.")
            if result.shortages:
                facts += "\nSURCHARGE :\n" + "\n".join(describe_shortage(sh) for sh in result.shortages)
            else:
                facts += " Toutes les échéances sont respectées."
            details = "Planning :\n" + format_plan(result.sessions)
            if result.shortages:
                details += "\n\n/!\\ " + "\n/!\\ ".join(describe_shortage(sh) for sh in result.shortages)
        return {"facts": _join(state.get("facts"), facts), "details": _join(state.get("details"), details)}

    def show(self, state: AgentState) -> dict:
        tasks = db.list_tasks(self.db_path)
        sessions = [scheduler.Session(x["task_id"], x["title"], x["start"], x["end"])
                    for x in db.load_plan(self.db_path)]
        todo = sum(1 for t in tasks if t["status"] == "todo")
        planning = format_plan(sessions) if sessions else \
            "Pas encore de planning (dites « planifie mes tâches »)." if todo else "Aucune session planifiée."
        facts = f"Vous avez {todo} tâche(s) à faire et {len(sessions)} session(s) planifiée(s). Détails ci-dessous."
        return {"facts": facts,
                "details": _join(f"Tâches :\n{format_tasks(tasks)}",
                                 f"Planning :\n{planning}",
                                 "\n".join(f"/!\\ {a}" for a in db.load_alerts(self.db_path)),
                                 f"Préférences : {fmt_prefs(self._prefs())}.")}

    # 3) répondre -----------------------------------------------------------
    def respond(self, state: AgentState) -> dict:
        """Par défaut la réponse est construite par le code à partir des résultats des outils
        (rapide, jamais d'invention). Le LLM n'écrit que pour « chat », ou si LLM_REPLY=1."""
        if state.get("direct_reply"):
            return {"reply": state["direct_reply"]}
        facts = state.get("facts", "")
        intent = state["understanding"].intent
        if intent != "chat" and not self.settings.llm_reply:
            return {"reply": facts}
        try:
            reply = self.llm_text.invoke([
                ("system", prompts.RESPOND_SYSTEM),
                ("human", prompts.respond_user(state["message"], facts)),
            ]).content.strip()
        except Exception:
            return {"reply": facts or "Je suis là pour gérer vos tâches et votre planning."}
        # garde-fou : un chiffre absent des résultats = invention -> on garde les faits bruts
        if facts and not set(re.findall(r"\d+", reply)) <= set(re.findall(r"\d+", facts)):
            reply = facts
        return {"reply": reply or facts or "D'accord."}


# ---------------------------------------------------------------- routage
def route_after_understand(state: AgentState) -> str:
    """Arête conditionnelle : choisit le nœud-outil selon l'intention."""
    if state.get("direct_reply"):
        return "respond"
    return {"add_tasks": "add_tasks", "plan": "plan", "show": "show", "complete": "complete",
            "postpone": "postpone", "set_preferences": "preferences",
            "chat": "respond"}[state["understanding"].intent]


def route_after_edit(state: AgentState) -> str:
    """Après une modification (fait, reporté, préférences) : on replanifie, sauf en cas de problème."""
    return "respond" if state.get("direct_reply") else "plan"
