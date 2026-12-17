"""Interface en ligne de commande (étape 1).

  python cli.py            -> discute avec l'assistant (Ollama doit tourner)
  python cli.py --demo     -> démonstration avec un FAUX LLM (aucun Ollama requis)
  python cli.py --sample   -> charge le scénario d'exemple et affiche le planning
  python cli.py --reset    -> efface les données puis quitte
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))   # pour "import assistant"

from datetime import datetime                               # noqa: E402

from assistant import db                                    # noqa: E402
from assistant.config import SAMPLE_SCENARIO, get_settings  # noqa: E402
from assistant.fake_llm import FakeLLM                      # noqa: E402
from assistant.graph import build_graph, build_llms, replan, run_turn  # noqa: E402


def show_turn(result: dict, seconds: float) -> None:
    """Affiche la réponse de l'agent, puis le détail (tâches / planning) s'il y en a."""
    print(f"\nAssistant > {result['reply']}")
    if result.get("details"):
        print("\n" + result["details"])
    print(f"\n({seconds:.1f} s)")


def load_sample(settings) -> None:
    """Charge le scénario d'exemple (semestre d'examens et de rendus) et calcule le planning."""
    n = db.import_scenario(settings.db_path, SAMPLE_SCENARIO, datetime.now())
    print(f"{n} tâches chargées depuis {SAMPLE_SCENARIO.name}.")
    result = replan(settings)
    print("\n" + result["details"])


def demo(settings) -> None:
    """Rejoue 3 messages avec un faux LLM : vérifie tout le graphe sans Ollama."""
    add = {"intent": "add_tasks", "tasks": [
        {"title": "Réviser IoT (DS)", "due": "22 décembre", "importance": 3},
        {"title": "Rapport", "due": "vendredi", "duration_h": 4, "importance": 3},
        {"title": "Réviser le cloud", "due": "cette semaine", "duration_h": 3, "importance": 2},
    ]}
    llm_json = FakeLLM([json.dumps(add), json.dumps({"intent": "show"}),
                        json.dumps({"intent": "plan"})])
    llm_text = FakeLLM(["(non utilisé : la réponse est construite par le code)"])
    with tempfile.TemporaryDirectory() as tmp:                 # base jetable : vos vraies données sont intactes
        graph = build_graph(llm_json, llm_text, replace(settings, db_path=Path(tmp) / "demo.db"))
        for msg in ["J'ai un DS d'IoT le 22 décembre, un rapport à rendre vendredi (priorité haute, "
                    "4 h de travail) et je veux réviser le cloud 3 h cette semaine.",
                    "Montre-moi mes tâches.", "Replanifie tout."]:
            print(f"\n{'=' * 70}\nVous > {msg}")
            t0 = time.perf_counter()
            show_turn(run_turn(graph, msg), time.perf_counter() - t0)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")                # accents corrects dans PowerShell
    parser = argparse.ArgumentParser(description="Assistant personnel intelligent (CLI)")
    parser.add_argument("--demo", action="store_true", help="démo avec un faux LLM (sans Ollama)")
    parser.add_argument("--sample", action="store_true", help="charge le scénario d'exemple puis quitte")
    parser.add_argument("--reset", action="store_true", help="efface les données puis quitte")
    args = parser.parse_args()
    settings = get_settings()

    if args.reset:
        db.reset_all(settings.db_path)
        print("Données effacées.")
        return
    if args.demo:
        demo(settings)
        return
    if args.sample:
        load_sample(settings)
        return

    llm_json, llm_text = build_llms(settings)
    graph = build_graph(llm_json, llm_text, settings)
    print(f"Assistant personnel (modèle : {settings.ollama_model}). /quit pour sortir, /reset pour tout effacer, /sample pour charger un exemple.")
    while True:
        try:
            msg = input("\nVous > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not msg:
            continue
        if msg == "/quit":
            break
        if msg == "/sample":
            load_sample(settings)
            continue
        if msg == "/reset":
            db.reset_all(settings.db_path)
            print("Données effacées.")
            continue
        t0 = time.perf_counter()
        show_turn(run_turn(graph, msg), time.perf_counter() - t0)


if __name__ == "__main__":
    main()
