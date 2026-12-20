"""LangGraph agent: the model picks one tool, the tool runs, the graph ends."""
import logging
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from app.rag import chains, memory
from app.rag.tools import make_tools

logger = logging.getLogger(__name__)

ROUTER = ("You route requests about an uploaded book. Always call exactly one tool. "
          "Never answer yourself. Use the chat history only to resolve references.")


class AgentState(TypedDict, total=False):
    messages: list
    question: str
    call: dict
    result: dict


def build_agent(get_llm, tools: list):
    by_name = {t.name: t for t in tools}

    def choose_tool(state: AgentState):
        history = memory.recent_history(state["messages"])
        prompt = [SystemMessage(ROUTER), *history, HumanMessage(state["question"])]
        calls = get_llm().bind_tools(tools).invoke(prompt).tool_calls
        if calls and calls[0]["name"] in by_name:
            return {"call": {"name": calls[0]["name"], "args": calls[0]["args"]}}
        # no usable choice: search the book, never answer from model knowledge
        return {"call": {"name": "search_book",
                         "args": {"question": state["question"]}}}

    def run_tool(state: AgentState):
        call = state["call"]
        try:
            result = by_name[call["name"]].invoke(call["args"])
        except Exception as e:
            if chains.is_rate_limit(e):
                raise
            logger.exception("Tool %s failed", call["name"])
            result = {"answer": "That tool could not complete the request. "
                                "Try rephrasing it.", "status": "tool_message", "docs": []}
        return {"result": result}

    graph = StateGraph(AgentState)
    graph.add_node("choose_tool", choose_tool)
    graph.add_node("run_tool", run_tool)
    graph.add_edge(START, "choose_tool")
    graph.add_edge("choose_tool", "run_tool")
    graph.add_edge("run_tool", END)
    return graph.compile()


def ask(store, get_llm, book: dict, messages: list[dict], question: str, **retrieval):
    """Same result keys as graph.ask, so the UI can use either."""
    agent = build_agent(get_llm, make_tools(store, get_llm, book, retrieval))
    state = agent.invoke({"messages": messages, "question": question})
    name, result = state["call"]["name"], state["result"]
    query = question
    if name == "search_book":
        standalone = result.get("standalone_question", question)
        query = result.get("query", standalone)
    steps = ["choose_tool", name, *result.get("steps", [])]
    return {**result, "query": query, "steps": steps}
