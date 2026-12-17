"""Faux modèle de chat pour la démo et les tests : aucune dépendance à Ollama."""
from __future__ import annotations

from langchain_core.messages import AIMessage


class FakeLLM:
    """Renvoie des réponses prévues à l'avance, dans l'ordre (la dernière est répétée)."""

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list = []                # historique des appels (utile pour les tests)

    def invoke(self, messages, **kwargs) -> AIMessage:
        self.calls.append(messages)
        text = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        return AIMessage(content=text)
