from langchain_core.messages import SystemMessage

from config import get_llm
from state import AgentState

PROMPT = (
    "You are an expert researcher. Answer questions thoroughly and accurately. "
    "Cite reasoning clearly. If you need more info, ask."
)


def researcher_node(state: AgentState) -> AgentState:
    llm = get_llm()
    messages = [SystemMessage(content=PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    return {
        "messages": [response],
        "next": "supervisor",
        "iteration": state["iteration"],
    }
