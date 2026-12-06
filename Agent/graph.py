from langgraph.graph import END, START, StateGraph

from nodes import (ALL_TOOLS_FOR_BINDING, load_system_prompt, make_limit_final_node, make_llm_node,
                   route_after_llm, route_after_tools, tools_node)
from state import MAX_ITERATIONS, AgentState, new_state


def build_graph(primary_llm, fallback_llm=None, system_prompt=None):
    """primary_llm / fallback_llm: LangChain chat models (e.g. ChatGroq, ChatGoogleGenerativeAI).
    If the primary fails (rate limit, outage, bad tool-call output) the fallback answers the same call."""
    system_prompt = system_prompt or load_system_prompt()

    tool_llm = primary_llm.bind_tools(ALL_TOOLS_FOR_BINDING)
    plain_llm = primary_llm
    if fallback_llm is not None:
        tool_llm = tool_llm.with_fallbacks([fallback_llm.bind_tools(ALL_TOOLS_FOR_BINDING)])
        plain_llm = primary_llm.with_fallbacks([fallback_llm])

    g = StateGraph(AgentState)
    g.add_node("llm", make_llm_node(tool_llm, system_prompt))
    g.add_node("tools", tools_node)
    g.add_node("limit_final", make_limit_final_node(plain_llm, system_prompt))

    g.add_edge(START, "llm")
    g.add_conditional_edges("llm", route_after_llm, {"tools": "tools", "end": END})
    g.add_conditional_edges("tools", route_after_tools, {"llm": "llm", "limit_final": "limit_final"})
    g.add_edge("limit_final", END)
    return g.compile()


_default_graph = None


def get_default_graph():
    """Graph with the LLMs from M6's llm_config.py. Contract: llm_config.get_llms() -> (primary, fallback)."""
    global _default_graph
    if _default_graph is None:
        from llm_config import get_llms
        primary, fallback = get_llms()
        _default_graph = build_graph(primary, fallback)
    return _default_graph


def run_agent(user_input, history=None, graph=None, max_iterations=MAX_ITERATIONS):
    """Run ONE user turn. Never raises.
    history: messages returned by the previous call (keeps the conversation, e.g. after the agent asked a question).
    Returns {"answer", "action" (final_answer | ask_user | limit_reached), "iterations", "tool_results", "messages"}."""
    history = list(history or [])
    if not isinstance(user_input, str) or not user_input.strip():
        return {"answer": "Please type a question about diabetes risk, symptoms, prevention or screening.",
                "action": "ask_user", "iterations": 0, "tool_results": [], "messages": history}
    try:
        graph = graph or get_default_graph()
        final = graph.invoke(new_state(history, user_input.strip(), max_iterations),
                             config={"recursion_limit": 3 * max_iterations + 10})
    except Exception as e:
        return {"answer": f"Sorry, something went wrong while running the agent ({type(e).__name__}: {e}).",
                "action": "error", "iterations": 0, "tool_results": [], "messages": history}
    return {"answer": final.get("final_answer") or "", "action": final.get("action"),
            "iterations": final.get("iteration", 0), "tool_results": final.get("tool_results", []),
            "messages": final["messages"]}


def export_graph_structure(graph, path="graph_structure.mmd"):
    """Writes the graph as a Mermaid diagram (deliverable: exported graph structure; M6 uses it for the diagram)."""
    mermaid = graph.get_graph().draw_mermaid()
    with open(path, "w", encoding="utf-8") as f:
        f.write(mermaid)
    return mermaid