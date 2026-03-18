from typing import Literal

from langgraph.graph import END, StateGraph

from agents import coder_node, researcher_node, supervisor_node, writer_node
from state import MAX_ITERATIONS, AgentState


def route(state: AgentState) -> Literal["researcher", "writer", "coder", "__end__"]:
    if state["iteration"] >= MAX_ITERATIONS or state["next"] == "finish":
        return END
    return state["next"]


def build_graph():
    sg = StateGraph(AgentState)

    sg.add_node("supervisor", supervisor_node)
    sg.add_node("researcher", researcher_node)
    sg.add_node("writer",     writer_node)
    sg.add_node("coder",      coder_node)

    sg.set_entry_point("supervisor")

    sg.add_conditional_edges(
        "supervisor",
        route,
        {"researcher": "researcher", "writer": "writer", "coder": "coder", END: END},
    )

    sg.add_edge("researcher", "supervisor")
    sg.add_edge("writer",     "supervisor")
    sg.add_edge("coder",      "supervisor")

    return sg.compile()


graph = build_graph()
