"""Mesure les performances et met à jour la section « Temps de réponse » du README.

  python scripts/benchmark.py            -> ordonnanceur + LLM réel (Ollama doit tourner)
  python scripts/benchmark.py --no-llm   -> ordonnanceur seulement
  python scripts/benchmark.py --no-write -> affiche les mesures sans modifier le README
"""
from __future__ import annotations

import argparse
import platform
import sys
import tempfile
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from assistant import db, scheduler                         # noqa: E402
from assistant.config import SAMPLE_SCENARIO, get_settings   # noqa: E402
from assistant.graph import build_graph, build_llms, run_turn  # noqa: E402

START, END = "<!-- BENCH:START -->", "<!-- BENCH:END -->"

# (message, intention attendue)
MESSAGES = [
    ("J'ai un DS d'IoT le 22 décembre, un rapport à rendre vendredi (priorité haute, 4 h de travail) "
     "et je veux réviser le cloud 3 h cette semaine", "add_tasks"),
    ("Ajoute aussi un TP de réseau pour demain, 2 h", "add_tasks"),
    ("Montre-moi mon planning", "show"),
    ("Replanifie tout", "plan"),
    ("J'ai terminé le TP réseau", "complete"),
    ("Reporte le rapport à lundi", "postpone"),
    ("Je veux travailler de 10h à 17h, 4 h max par jour", "set_preferences"),
    ("Bonjour, que peux-tu faire ?", "chat"),
]


def bench_scheduler() -> str:
    """Temps de calcul du planning sur le scénario d'exemple (11 tâches)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "b.db"
        now = datetime.now()
        db.import_scenario(path, SAMPLE_SCENARIO, now)
        tasks = [scheduler.Task(t["id"], t["title"], t["due"], t["duration_h"], t["importance"])
                 for t in db.list_tasks(path)]
    runs = 200
    t0 = time.perf_counter()
    for _ in range(runs):
        result = scheduler.build_plan(tasks, scheduler.Prefs(), now)
    ms = (time.perf_counter() - t0) / runs * 1000
    return (f"- Ordonnanceur : **{ms:.1f} ms** en moyenne pour {len(tasks)} tâches "
            f"({len(result.sessions)} sessions), moyenne de {runs} calculs.")


def bench_llm(settings) -> str:
    """Temps de bout en bout (LLM compris) de chaque type de message."""
    with tempfile.TemporaryDirectory() as tmp:
        s = replace(settings, db_path=Path(tmp) / "b.db")
        graph = build_graph(*build_llms(s), s)
        t0 = time.perf_counter()
        warm = run_turn(graph, "Bonjour")
        warmup = time.perf_counter() - t0
        if "Ollama" in warm["reply"] and "joindre" in warm["reply"]:
            return "- LLM : non mesuré (Ollama injoignable)."
        rows, correct = [], 0
        for message, expected in MESSAGES:
            t0 = time.perf_counter()
            state = run_turn(graph, message)
            seconds = time.perf_counter() - t0
            got = state["understanding"].intent if "understanding" in state else "(erreur)"
            correct += got == expected
            rows.append(f"| {message[:58]}{'…' if len(message) > 58 else ''} | {expected} | {got} | {seconds:.1f} s |")
        slowest = max(float(r.rsplit("|", 2)[1].strip().split()[0]) for r in rows)
    table = "\n".join(["| Message | Intention attendue | Intention détectée | Temps |", "|---|---|---|---|", *rows])
    return (f"- LLM `{settings.ollama_model}` : chargement du modèle (1er message) {warmup:.1f} s ; "
            f"intention correcte pour **{correct}/{len(MESSAGES)}** messages ; plus lent : {slowest:.1f} s.\n\n{table}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true", help="ne mesure pas le LLM")
    parser.add_argument("--no-write", action="store_true", help="n'écrit pas dans le README")
    args = parser.parse_args()
    settings = get_settings()

    lines = [f"Mesuré le {datetime.now():%d/%m/%Y} sur {platform.system()} {platform.release()}, "
             f"Python {platform.python_version()}, sans GPU.", "", bench_scheduler()]
    if not args.no_llm:
        lines += ["", bench_llm(settings)]
    block = "\n".join(lines)
    print(block)

    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8") if readme.exists() else ""
    if START in text and END in text and not args.no_write:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        readme.write_text(f"{head}{START}\n{block}\n{END}{tail}", encoding="utf-8")
        print("\nREADME.md mis à jour.")


if __name__ == "__main__":
    main()
