from langchain_core.messages import SystemMessage

from config import get_llm
from state import AgentState

PROMPT = (
    "You are an expert software engineer. Write clean, correct code with brief "
    "explanations. Prefer Python unless specified otherwise."
)


def coder_node(state: AgentState) -> AgentState:
    llm = get_llm()
    messages = [SystemMessage(content=PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    return {
        "messages": [response],
        "next": "supervisor",
        "iteration": state["iteration"],
    }
