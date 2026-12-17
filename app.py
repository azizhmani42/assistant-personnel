"""Interface Streamlit : chat + panneau Tâches + panneau Planning.

Lancer :  streamlit run app.py
"""
from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))   # pour "import assistant"

import pandas as pd          # noqa: E402  (installé avec Streamlit)
import streamlit as st       # noqa: E402

from assistant import db, scheduler                                    # noqa: E402
from assistant.config import SAMPLE_SCENARIO, get_settings             # noqa: E402
from assistant.graph import build_graph, build_llms, replan, run_turn  # noqa: E402
from assistant.ics import build_ics                                    # noqa: E402
from assistant.nodes import fmt_hours, fmt_minutes, fr_day             # noqa: E402

st.set_page_config(page_title="Assistant personnel intelligent", layout="wide")
settings = get_settings()


@st.cache_resource
def get_graph():
    """Le graphe (et les clients Ollama) est créé une seule fois par session serveur."""
    llm_json, llm_text = build_llms(settings)
    return build_graph(llm_json, llm_text, settings)


# ------------------------------------------------------------------ état de la session
if "messages" not in st.session_state:
    st.session_state.messages = []       # historique : {"role", "content", "seconds"}


def load_sessions() -> list[scheduler.Session]:
    return [scheduler.Session(x["task_id"], x["title"], x["start"], x["end"])
            for x in db.load_plan(settings.db_path)]


# ------------------------------------------------------------------ traitement du message
prompt = st.chat_input("Ex. : j'ai un DS d'IoT le 22 décembre et un rapport à rendre vendredi (4 h)")
if prompt:
    with st.spinner("Je réfléchis..."):
        t0 = time.perf_counter()
        result = get_graph().invoke({"message": prompt,
                                     "now": datetime.now().isoformat(timespec="minutes")})
        seconds = time.perf_counter() - t0
    st.session_state.messages.append({"role": "user", "content": prompt, "seconds": None})
    st.session_state.messages.append({"role": "assistant", "content": result["reply"],
                                      "seconds": seconds})

# ------------------------------------------------------------------ barre latérale
with st.sidebar:
    st.header("Assistant personnel")
    st.caption(f"Modèle : {settings.ollama_model}")

    tasks_all = db.list_tasks(settings.db_path)
    sessions = load_sessions()
    ics_text = build_ics(
        sessions,
        descriptions={t["id"]: f"Échéance : {fr_day(t['due'])}" for t in tasks_all if t["due"]},
    )
    st.download_button("Exporter le planning (.ics)", data=ics_text, file_name="planning.ics",
                       mime="text/calendar", disabled=not sessions)

    st.divider()
    if st.button("Charger un scénario d'exemple"):
        db.import_scenario(settings.db_path, SAMPLE_SCENARIO, datetime.now())
        replan(settings)
        st.session_state.messages.append({"role": "assistant", "seconds": None,
                                          "content": "Scénario d'exemple chargé et planifié."})
        st.rerun()

    confirm = st.checkbox("Je confirme l'effacement")
    if st.button("Réinitialiser les données", disabled=not confirm):
        db.reset_all(settings.db_path)
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------------ affichage (après le traitement)
left, right = st.columns([3, 2])

with left:
    st.subheader("Discussion")
    if not st.session_state.messages:
        st.info("Décrivez vos tâches en français. Exemples : « j'ai un DS d'IoT le 22 décembre », "
                "« j'ai terminé le rapport », « reporte le TP à lundi », « je travaille de 10h à 17h ».")
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"].replace("\n", "  \n"))      # conserve les retours à la ligne
            if m["seconds"] is not None:
                st.caption(f"{m['seconds']:.1f} s")

with right:
    st.subheader("Tâches")
    tasks = db.list_tasks(settings.db_path)
    if tasks:
        df = pd.DataFrame([{
            "Titre": t["title"],
            "Échéance": fr_day(t["due"]) if t["due"] else "-",
            "Durée": fmt_hours(t["duration_h"]),
            "Importance": t["importance"],
            "Statut": "à faire" if t["status"] == "todo" else "fait",
        } for t in tasks])
        st.dataframe(df, hide_index=True)
    else:
        st.write("Aucune tâche pour le moment.")

    st.subheader("Planning")
    for warning in db.load_alerts(settings.db_path):
        st.warning(warning)
    sessions = load_sessions()
    if sessions:
        current = None
        for s in sessions:
            if s.start.date() != current:
                current = s.start.date()
                st.markdown(f"**{fr_day(current)}**")
            st.markdown(f"- {s.start:%H:%M}–{s.end:%H:%M} · {s.title} ({fmt_minutes(s.minutes)})")
    else:
        st.write("Aucune session planifiée.")
