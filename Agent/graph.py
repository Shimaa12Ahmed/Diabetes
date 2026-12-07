from langgraph.graph import END, START, StateGraph

from llm_config import (
    configured_provider_names,
    runtime_fallback_exceptions,
    tag_provider_runnable,
)
from nodes import (ALL_TOOLS_FOR_BINDING, load_system_prompt, make_limit_final_node, make_llm_node,
                   route_after_llm, route_after_tools, tools_node)
from state import MAX_ITERATIONS, AgentState, new_state


def build_graph(
    primary_llm,
    fallback_llm=None,
    system_prompt=None,
    primary_provider=None,
    fallback_provider=None,
):
    """primary_llm / fallback_llm: LangChain chat models (e.g. ChatGroq, ChatGoogleGenerativeAI).
    Only transient transport, rate-limit, and server errors trigger failover.
    Authentication and request/configuration errors remain visible to the caller."""
    system_prompt = system_prompt or load_system_prompt()

    tool_primary = primary_llm.bind_tools(ALL_TOOLS_FOR_BINDING)
    plain_primary = primary_llm
    if primary_provider:
        tool_primary = tag_provider_runnable(tool_primary, primary_provider)
        plain_primary = tag_provider_runnable(plain_primary, primary_provider)

    tool_llm = tool_primary
    plain_llm = plain_primary
    if fallback_llm is not None:
        retryable_errors = runtime_fallback_exceptions()
        tool_fallback = fallback_llm.bind_tools(ALL_TOOLS_FOR_BINDING)
        plain_fallback = fallback_llm
        if fallback_provider:
            tool_fallback = tag_provider_runnable(tool_fallback, fallback_provider)
            plain_fallback = tag_provider_runnable(plain_fallback, fallback_provider)
        tool_llm = tool_llm.with_fallbacks(
            [tool_fallback],
            exceptions_to_handle=retryable_errors,
        )
        plain_llm = plain_primary.with_fallbacks(
            [plain_fallback], exceptions_to_handle=retryable_errors
        )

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
        primary_provider, fallback_provider = configured_provider_names()
        _default_graph = build_graph(
            primary,
            fallback,
            primary_provider=primary_provider,
            fallback_provider=fallback_provider,
        )
    return _default_graph


def run_agent(user_input, history=None, graph=None, max_iterations=MAX_ITERATIONS):
    """Run ONE user turn. Never raises.
    history: messages returned by the previous call (keeps the conversation, e.g. after the agent asked a question).
    Returns {"answer", "action" (final_answer | ask_user | limit_reached), "iterations", "tool_results", "messages"}."""
    history = list(history or [])
    history_size = len(history)
    if not isinstance(user_input, str) or not user_input.strip():
        return {"answer": "Please type a question about diabetes risk, symptoms, prevention or screening.",
                "action": "ask_user", "iterations": 0, "tool_results": [], "messages": history, "providers": []}
    try:
        graph = graph or get_default_graph()
        final = graph.invoke(new_state(history, user_input.strip(), max_iterations),
                             config={"recursion_limit": 3 * max_iterations + 10})
    except Exception as e:
        return {"answer": f"Sorry, something went wrong while running the agent ({type(e).__name__}). Check the provider and tool configuration.",
                "action": "error", "iterations": 0, "tool_results": [], "messages": history, "providers": []}
    providers = []
    for message in final.get("messages", [])[history_size:]:
        provider = (getattr(message, "response_metadata", {}) or {}).get("diabetes_provider")
        if provider and provider not in providers:
            providers.append(provider)
    return {"answer": final.get("final_answer") or "", "action": final.get("action"),
            "iterations": final.get("iteration", 0), "tool_results": final.get("tool_results", []),
            "messages": final["messages"], "providers": providers}


def export_graph_structure(graph, path="graph_structure.mmd"):
    """Writes the graph as a Mermaid diagram (deliverable: exported graph structure; M6 uses it for the diagram)."""
    mermaid = graph.get_graph().draw_mermaid()
    with open(path, "w", encoding="utf-8") as f:
        f.write(mermaid)
    return mermaid
