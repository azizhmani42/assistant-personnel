"""Interface Streamlit : discussion, indicateurs, planning par jour et liste des tâches.

Lancer :  streamlit run app.py
"""
from __future__ import annotations

import html
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))   # pour "import assistant"

import pandas as pd          # noqa: E402  (installé avec Streamlit)
import streamlit as st       # noqa: E402

from assistant import db, scheduler                                    # noqa: E402
from assistant.config import SAMPLE_SCENARIO, get_settings             # noqa: E402
from assistant.graph import build_graph, build_llms, replan            # noqa: E402
from assistant.ics import build_ics                                    # noqa: E402
from assistant.nodes import fmt_hours, fmt_minutes, fr_day            # noqa: E402

st.set_page_config(page_title="Assistant personnel intelligent", layout="wide", initial_sidebar_state="expanded")
settings = get_settings()

PALETTE = ["#1F3A5F", "#0F766E", "#B45309", "#6D28D9", "#0369A1", "#9F1239", "#4D7C0F", "#475569"]
IMPORTANCE = {1: "Basse", 2: "Normale", 3: "Haute"}
EXAMPLES = [
    "J'ai un DS d'IoT le 22 décembre et un rapport à rendre vendredi (priorité haute, 4 h)",
    "Montre-moi mon planning",
    "Je veux travailler de 10h à 17h, 4 h max par jour",
]

st.markdown("""
<style>
.block-container, [data-testid="stMainBlockContainer"] {max-width: 100% !important; padding: 3.4rem 2.6rem 2rem !important;}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stAppDeployButton"], [data-testid="stDeployButton"], [data-testid="stMainMenu"], #MainMenu,
[data-testid="stDecoration"], footer {display: none !important;}
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] {display: none !important;}
section[data-testid="stSidebar"] {border-right: 1px solid #E2E8F0;}

.topbar {display: flex; justify-content: space-between; align-items: flex-end; padding-bottom: 14px;
         border-bottom: 2px solid #1F3A5F; margin-bottom: 20px;}
.topbar h1 {margin: 0; padding: 0; font-size: 1.75rem; line-height: 1.25; font-weight: 700; color: #1F3A5F;}
.topbar p {margin: 4px 0 0; color: #64748B; font-size: .93rem;}
.topbar .meta {color: #64748B; font-size: .8rem; text-align: right; line-height: 1.6;}

.section {font-size: .75rem; font-weight: 700; color: #475569; text-transform: uppercase;
          letter-spacing: .09em; margin: 2px 0 10px;}
.sb-label {font-size: .7rem; font-weight: 700; color: #64748B; text-transform: uppercase;
           letter-spacing: .09em; margin: 14px 0 6px;}

.stat {background: #fff; border: 1px solid #E2E8F0; border-top: 3px solid #1F3A5F; border-radius: 4px;
       padding: 14px 16px 12px;}
.stat .l {font-size: .7rem; color: #64748B; text-transform: uppercase; letter-spacing: .08em; font-weight: 700;}
.stat .v {font-size: 1.8rem; font-weight: 700; color: #1F3A5F; line-height: 1.3;}
.stat .s {font-size: .78rem; color: #64748B;}
.stat.warn {border-top-color: #B45309;}
.stat.warn .v {color: #B45309;}

.day {background: #fff; border: 1px solid #E2E8F0; border-radius: 4px; padding: 12px 14px; margin-bottom: 12px;}
.day-title {display: flex; justify-content: space-between; align-items: baseline; padding-bottom: 8px;
            margin-bottom: 6px; border-bottom: 1px solid #EDF2F7; font-weight: 700; color: #1A202C;}
.day-title .tag {font-size: .68rem; font-weight: 700; text-transform: uppercase; letter-spacing: .07em;
                 color: #1F3A5F; background: #E8EEF6; padding: 2px 7px; border-radius: 3px; margin-left: 8px;}
.day-title .tot {font-weight: 500; color: #64748B; font-size: .82rem;}
.sess {display: flex; gap: 14px; align-items: center; padding: 7px 10px; margin: 4px 0;
       border-left: 4px solid #1F3A5F; background: #F8FAFC; border-radius: 3px; font-size: .92rem;}
.sess .t {font-variant-numeric: tabular-nums; color: #334155; min-width: 108px; font-weight: 600;}
.sess .n {font-weight: 600; color: #1A202C;}
.sess .due {margin-left: auto; color: #94A3B8; font-size: .76rem; white-space: nowrap;}
.sess .d {color: #64748B; font-size: .8rem; white-space: nowrap; min-width: 52px; text-align: right;}

.alert {background: #FFFBEB; border: 1px solid #F3E2B3; border-left: 4px solid #B45309; color: #5B3A0A;
        padding: 10px 14px; border-radius: 4px; margin-bottom: 10px; font-size: .9rem;}
.alert b {text-transform: uppercase; font-size: .7rem; letter-spacing: .08em; color: #B45309;}

[data-testid="stChatMessage"] {background: #F8FAFC; border: 1px solid #EDF2F7; border-radius: 4px; padding: 10px 14px;}
.who {font-size: .7rem; font-weight: 700; text-transform: uppercase; letter-spacing: .08em; color: #64748B; margin-bottom: 3px;}
.stButton > button, .stDownloadButton > button {border-radius: 4px; font-weight: 500;}
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []       # historique : {"role", "content", "seconds"}


@st.cache_resource
def get_graph():
    """Le graphe (et les clients Ollama) est créé une seule fois par session serveur."""
    llm_json, llm_text = build_llms(settings)
    return build_graph(llm_json, llm_text, settings)


def ask_example(text: str) -> None:
    st.session_state.pending = text      # traité au prochain passage du script


def day_label(day: date, today: date) -> str:
    tag = {today: "Aujourd'hui", today + timedelta(1): "Demain"}.get(day)
    return fr_day(day) + (f'<span class="tag">{tag}</span>' if tag else "")


# ------------------------------------------------------------------ traitement du message
prompt = st.chat_input("Décrivez vos tâches, par exemple : « j'ai un rapport à rendre vendredi, 4 h »") \
    or st.session_state.pop("pending", None)
if prompt:
    with st.spinner("Analyse en cours"):
        t0 = time.perf_counter()
        result = get_graph().invoke({"message": prompt,
                                     "now": datetime.now().isoformat(timespec="minutes")})
        seconds = time.perf_counter() - t0
    st.session_state.messages.append({"role": "user", "content": prompt, "seconds": None})
    st.session_state.messages.append({"role": "assistant", "content": result["reply"], "seconds": seconds})

# ------------------------------------------------------------------ données (après traitement)
tasks = db.list_tasks(settings.db_path)
sessions = [scheduler.Session(x["task_id"], x["title"], x["start"], x["end"])
            for x in db.load_plan(settings.db_path)]
alerts = db.load_alerts(settings.db_path)
todo = [t for t in tasks if t["status"] == "todo"]
due_of = {t["id"]: t["due"] for t in tasks}

# ------------------------------------------------------------------ barre latérale
with st.sidebar:
    st.markdown('<div class="section">Assistant personnel</div>', unsafe_allow_html=True)
    st.caption(f"Modèle local : {settings.ollama_model}")

    st.markdown('<div class="sb-label">Export</div>', unsafe_allow_html=True)
    ics_text = build_ics(sessions, descriptions={t["id"]: f"Échéance : {fr_day(t['due'])}"
                                                 for t in tasks if t["due"]})
    st.download_button("Exporter le planning (.ics)", data=ics_text, file_name="planning.ics",
                       mime="text/calendar", disabled=not sessions, use_container_width=True)

    st.markdown('<div class="sb-label">Données</div>', unsafe_allow_html=True)
    if st.button("Charger un scénario d'exemple", use_container_width=True):
        db.import_scenario(settings.db_path, SAMPLE_SCENARIO, datetime.now())
        replan(settings)
        st.session_state.messages.append({"role": "assistant", "seconds": None,
                                          "content": "Scénario d'exemple chargé et planifié."})
        st.rerun()
    confirm = st.checkbox("Je confirme l'effacement")
    if st.button("Réinitialiser les données", disabled=not confirm, use_container_width=True):
        db.reset_all(settings.db_path)
        st.session_state.messages = []
        st.rerun()

    st.markdown('<div class="sb-label">Projet</div>', unsafe_allow_html=True)
    st.caption("ENSTAB, projet d'IA avancée. Agent LangGraph, modèle local Ollama, stockage SQLite.")

# ------------------------------------------------------------------ en-tête
st.markdown(
    '<div class="topbar"><div><h1>Assistant personnel intelligent</h1>'
    "<p>Gestion des tâches et planification automatique à partir de phrases en français.</p></div>"
    f'<div class="meta">Modèle local : {html.escape(settings.ollama_model)}<br>Stockage : SQLite</div></div>',
    unsafe_allow_html=True)

# ------------------------------------------------------------------ indicateurs
planned_min = sum(s.minutes for s in sessions)
days_planned = {s.start.date() for s in sessions}
next_due = min((t["due"] for t in todo if t["due"]), default=None)
cards = [
    ("Tâches à faire", str(len(todo)),
     f"Prochaine échéance : {fr_day(next_due)}" if next_due else "Aucune échéance", ""),
    ("Sessions planifiées", str(len(sessions)),
     f"Du {fr_day(min(days_planned))} au {fr_day(max(days_planned))}" if sessions else "Aucun planning", ""),
    ("Charge planifiée", fmt_minutes(planned_min),
     f"{fmt_minutes(planned_min // len(days_planned))} par jour en moyenne" if sessions else "-", ""),
    ("Alertes de surcharge", str(len(alerts)),
     "Échéances à risque : voir le planning" if alerts else "Toutes les échéances sont tenues",
     "warn" if alerts else ""),
]
for col, (label, value, sub, css) in zip(st.columns(4, gap="medium"), cards):
    col.markdown(f'<div class="stat {css}"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{html.escape(sub)}</div></div>', unsafe_allow_html=True)
st.write("")

# ------------------------------------------------------------------ corps de page
left, right = st.columns(2, gap="large")

with left:
    st.markdown('<div class="section">Discussion</div>', unsafe_allow_html=True)
    with st.container(height=500, border=True):
        if not st.session_state.messages:
            st.caption("Exemples de demandes :")
            for i, text in enumerate(EXAMPLES):
                st.button(text, key=f"ex{i}", on_click=ask_example, args=(text,), use_container_width=True)
        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                who = "Vous" if m["role"] == "user" else "Assistant"
                st.markdown(f'<div class="who">{who}</div>', unsafe_allow_html=True)
                st.markdown(m["content"].replace("\n", "  \n"))      # conserve les retours à la ligne
                if m["seconds"] is not None:
                    st.caption(f"Temps de réponse : {m['seconds']:.1f} s")

with right:
    tab_plan, tab_tasks = st.tabs(["Planning", "Tâches"])

    with tab_plan:
        with st.container(height=468, border=False):
            for text in alerts:
                st.markdown(f'<div class="alert"><b>Surcharge</b><br>{html.escape(text)}</div>',
                            unsafe_allow_html=True)
            if not sessions:
                st.info("Aucune session planifiée pour le moment.")
            by_day = defaultdict(list)
            for s in sessions:
                by_day[s.start.date()].append(s)
            today = datetime.now().date()
            for day, items in by_day.items():
                rows = "".join(
                    f'<div class="sess" style="border-left-color:{PALETTE[s.task_id % len(PALETTE)]}">'
                    f'<span class="t">{s.start:%H:%M}–{s.end:%H:%M}</span><span class="n">{html.escape(s.title)}</span>'
                    f'<span class="due">{("échéance " + fr_day(due_of[s.task_id])) if due_of.get(s.task_id) else ""}</span>'
                    f'<span class="d">{fmt_minutes(s.minutes)}</span></div>' for s in items)
                total = fmt_minutes(sum(s.minutes for s in items))
                st.markdown(f'<div class="day"><div class="day-title"><div>{day_label(day, today)}</div>'
                            f'<span class="tot">{total} de travail</span></div>{rows}</div>',
                            unsafe_allow_html=True)

    with tab_tasks:
        if tasks:
            st.dataframe(pd.DataFrame([{
                "Titre": t["title"],
                "Échéance": fr_day(t["due"]) if t["due"] else "-",
                "Durée": fmt_hours(t["duration_h"]),
                "Importance": IMPORTANCE[t["importance"]],
                "Statut": "à faire" if t["status"] == "todo" else "fait",
            } for t in tasks]), hide_index=True, height=468)
        else:
            st.info("Aucune tâche pour le moment.")
