from langchain_core.messages import SystemMessage

from config import get_llm
from state import AgentState

PROMPT = (
    "You are a skilled writer and editor. Draft, summarize, or improve text "
    "as requested. Be clear, concise, and engaging."
)


def writer_node(state: AgentState) -> AgentState:
    llm = get_llm(temperature=0.2)
    messages = [SystemMessage(content=PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    return {
        "messages": [response],
        "next": "supervisor",
        "iteration": state["iteration"],
    }
