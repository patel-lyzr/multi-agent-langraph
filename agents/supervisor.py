from langchain_core.messages import SystemMessage

from config import get_llm
from state import AgentState

PROMPT = """You are a supervisor routing user requests to the correct specialist.

Available workers:
- researcher  — factual questions, lookups, analysis, explanations
- writer      — drafting, summarizing, editing, creative text
- coder       — writing, debugging, or explaining code

Given the conversation so far, decide which worker should act next.
If the task is fully complete, respond with FINISH.

Reply with ONLY one word: researcher, writer, coder, or FINISH."""


def supervisor_node(state: AgentState) -> AgentState:
    llm = get_llm()
    messages = [SystemMessage(content=PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    decision = response.content.strip().lower()

    if decision not in {"researcher", "writer", "coder"}:
        decision = "finish"

    return {
        "messages": [],
        "next": decision,
        "iteration": state["iteration"] + 1,
    }
