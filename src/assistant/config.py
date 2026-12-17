"""Configuration : valeurs par défaut, surchargées par le fichier .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import time
from pathlib import Path

from dotenv import load_dotenv

# Racine du projet (le dossier qui contient cli.py / app.py)
ROOT = Path(__file__).resolve().parents[2]
SAMPLE_SCENARIO = ROOT / "data" / "sample" / "scenario.json"


def parse_hhmm(value: str) -> time:
    """Convertit "09:30" en objet time (ValueError si le format est faux)."""
    hours, minutes = value.strip().split(":")
    return time(int(hours), int(minutes))


@dataclass(frozen=True)
class Settings:
    # --- LLM local (Ollama)
    ollama_model: str = "qwen2.5:3b"
    ollama_base_url: str = "http://localhost:11434"
    ollama_num_ctx: int = 2048          # petit contexte = moins de RAM, plus rapide
    ollama_keep_alive: str = "30m"      # garde le modèle en mémoire entre deux messages
    ollama_timeout_s: float = 90.0
    # --- Stockage
    db_path: Path = ROOT / "data" / "assistant.db"
    # --- Préférences de planning par défaut (modifiables dans le chat, stockées en SQLite)
    work_start: str = "09:00"
    work_end: str = "18:00"
    lunch_start: str = "12:30"          # chaîne vide = pas de pause déjeuner
    lunch_end: str = "13:30"
    max_hours_per_day: float = 6.0
    break_min: int = 10                 # pause entre deux sessions
    default_duration_h: float = 1.0     # durée si l'utilisateur n'en donne pas
    horizon_days: int = 30              # on ne planifie pas au-delà
    llm_reply: bool = False             # True : le LLM reformule la réponse (plus lent, risque d'invention)


def get_settings() -> Settings:
    """Lit le .env (s'il existe) et renvoie les réglages."""
    load_dotenv(ROOT / ".env")
    d = Settings()

    def env(name: str, default):
        return os.getenv(name) or default   # variable absente ou vide -> défaut

    db_path = Path(env("DB_PATH", "data/assistant.db"))
    if not db_path.is_absolute():
        db_path = ROOT / db_path

    return Settings(
        ollama_model=env("OLLAMA_MODEL", d.ollama_model),
        ollama_base_url=env("OLLAMA_BASE_URL", d.ollama_base_url),
        ollama_num_ctx=int(env("OLLAMA_NUM_CTX", d.ollama_num_ctx)),
        ollama_keep_alive=env("OLLAMA_KEEP_ALIVE", d.ollama_keep_alive),
        ollama_timeout_s=float(env("OLLAMA_TIMEOUT_S", d.ollama_timeout_s)),
        db_path=db_path,
        work_start=env("WORK_START", d.work_start),
        work_end=env("WORK_END", d.work_end),
        lunch_start=os.getenv("LUNCH_START", d.lunch_start),   # vide autorisé
        lunch_end=os.getenv("LUNCH_END", d.lunch_end),
        max_hours_per_day=float(env("MAX_HOURS_PER_DAY", d.max_hours_per_day)),
        break_min=int(env("BREAK_MIN", d.break_min)),
        default_duration_h=float(env("DEFAULT_DURATION_H", d.default_duration_h)),
        horizon_days=int(env("HORIZON_DAYS", d.horizon_days)),
        llm_reply=os.getenv("LLM_REPLY", "0").strip().lower() in ("1", "true", "oui", "yes"),
    )
