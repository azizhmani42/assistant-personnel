"""Assemblage du graphe LangGraph (un seul graphe, un seul agent)."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from langgraph.graph import END, START, StateGraph

from .config import Settings
from .nodes import AssistantNodes, route_after_edit, route_after_understand
from .state import AgentState


def build_llms(settings: Settings) -> tuple[Any, Any]:
    """Crée les deux clients Ollama : un pour le JSON, un pour le texte."""
    from langchain_ollama import ChatOllama     # import ici : pas nécessaire pour les tests

    common = dict(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0,
        num_ctx=settings.ollama_num_ctx,
        keep_alive=settings.ollama_keep_alive,
        client_kwargs={"timeout": settings.ollama_timeout_s},
    )
    llm_json = ChatOllama(**common, format="json", num_predict=400)
    llm_text = ChatOllama(**common, num_predict=150)
    return llm_json, llm_text


def build_graph(llm_json: Any, llm_text: Any, settings: Settings):
    """Construit et compile le graphe.

    START -> understand -> (selon l'intention)
        add_tasks -> plan -> respond
        complete / postpone / preferences -> plan -> respond   (ou -> respond si problème)
        plan -> respond
        show -> respond
        chat -> respond
    respond -> END
    """
    nodes = AssistantNodes(llm_json, llm_text, settings)
    g = StateGraph(AgentState)
    g.add_node("understand", nodes.understand)
    g.add_node("add_tasks", nodes.add_tasks)
    g.add_node("complete", nodes.complete)
    g.add_node("postpone", nodes.postpone)
    g.add_node("preferences", nodes.preferences)
    g.add_node("plan", nodes.plan)
    g.add_node("show", nodes.show)
    g.add_node("respond", nodes.respond)

    g.add_edge(START, "understand")
    g.add_conditional_edges(
        "understand",
        route_after_understand,
        {name: name for name in ("add_tasks", "plan", "show", "complete",
                                 "postpone", "preferences", "respond")},
    )
    g.add_edge("add_tasks", "plan")                      # après un ajout, on replanifie
    for name in ("complete", "postpone", "preferences"):
        g.add_conditional_edges(name, route_after_edit, {"plan": "plan", "respond": "respond"})
    g.add_edge("plan", "respond")
    g.add_edge("show", "respond")
    g.add_edge("respond", END)
    return g.compile()


def replan(settings: Settings, now: datetime | None = None) -> AgentState:
    """Recalcule le planning sans passer par le LLM (ex. après le chargement du scénario)."""
    now = now or datetime.now()
    return AssistantNodes(None, None, settings).plan({"now": now.isoformat(timespec="minutes")})


def run_turn(graph, message: str, now: datetime | None = None) -> AgentState:
    """Traite un message utilisateur et renvoie l'état final (reply, details...)."""
    now = now or datetime.now()
    return graph.invoke({"message": message, "now": now.isoformat(timespec="minutes")})
