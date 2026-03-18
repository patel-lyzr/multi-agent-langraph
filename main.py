import sys

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

load_dotenv()

from graph import graph  # noqa: E402 — load_dotenv must run first
from state import AgentState


def run(task: str) -> str:
    initial_state: AgentState = {
        "messages": [HumanMessage(content=task)],
        "next": "supervisor",
        "iteration": 0,
    }
    result = graph.invoke(initial_state)
    for msg in reversed(result["messages"]):
        if hasattr(msg, "content") and msg.content:
            return msg.content
    return ""


if __name__ == "__main__":
    task = "what is ai?"
    print(run(task))
