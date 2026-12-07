import json
import sys
from pathlib import Path

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

# M5's files use flat imports, so the Tool_Layer folder must be on the path.
ROOT = Path(__file__).resolve().parent.parent
TOOL_LAYER = ROOT / "Tool_Layer"
if str(TOOL_LAYER) not in sys.path:
    sys.path.insert(0, str(TOOL_LAYER))

from iteration_logger import log_iteration  # noqa: E402
from tool_node import tool_node  # noqa: E402

from agent_tools import ALL_TOOLS as ALL_TOOLS_FOR_BINDING  # noqa: E402
from state import MAX_ITERATIONS  # noqa: E402

ASK_TAG = "[ASK_USER]"  # the LLM starts its message with this tag when it needs information

DEFAULT_SYSTEM_PROMPT = f"""You are a Diabetes Risk Assessment Assistant for EDUCATIONAL purposes only.
You are NOT a doctor: never diagnose and never give treatment decisions.

You have 3 tools:
- predict_diabetes_risk: ML risk estimate. Needs ALL 8 measurements from the user.
- search_documents: semantic search over diabetes education documents (returns passages + source).
- query_graph: relationships between conditions, symptoms, risk factors and tests.

How to work:
1. Read the request and the previous tool results, then choose ONE action: call tool(s), ask the user, or answer.
2. Use only the tools that the request needs. Stop as soon as you have enough information; do not use tools just to use them.
3. If a required value is missing, do NOT guess. Ask the user for it: start your message with {ASK_TAG} and ask one short question.
4. If a tool returns {{"status": "error"}}, read the message: fix the arguments and retry once, use available_names for the graph, or explain the problem to the user.
5. Your final answer must be based ONLY on tool results. Never invent numbers, facts or sources. Name the source of every fact (document title/source, graph, ML model). If the tools found nothing, say so.
6. Do not repeat a tool call that already has the same input.
7. Always remind the user that this is an educational estimate, not a medical diagnosis.
8. You have at most {MAX_ITERATIONS} iterations per question."""


def load_system_prompt():
    """Use M6's system_prompt.txt (repo root or Agent/) if it exists, otherwise the default above."""
    for path in (ROOT / "system_prompt.txt", Path(__file__).parent / "system_prompt.txt"):
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                # make sure the ask-user convention is known even if M6's prompt forgot it
                if ASK_TAG not in text:
                    text += (f"\n\nIf you need missing information from the user, start your message "
                             f"with {ASK_TAG} and ask one short question.")
                return text
    return DEFAULT_SYSTEM_PROMPT


def _text(content):
    """Message content can be a string or a list of blocks (Gemini/Anthropic). Return plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content or "")


def _llm_failure_message(exc):
    """Give actionable, credential-safe errors without exposing SDK details."""
    error_name = type(exc).__name__
    if error_name in {"AuthenticationError", "PermissionDeniedError", "UnauthorizedError"}:
        return (
            "The language model rejected its credentials or access permissions. "
            "Check the configured API key and model access; provider failover was not used for this error."
        )
    if error_name in {"BadRequestError", "NotFoundError", "UnprocessableEntityError"}:
        return (
            "The language model rejected the request or model configuration. "
            "Check the configured model name and tool schema; provider failover was not used for this error."
        )
    return "The language model is unavailable right now. Please try again in a moment."


# ---------------------------------------------------------------- LLM node
def make_llm_node(llm_with_tools, system_prompt):
    def llm_node(state):
        iteration = state.get("iteration", 0) + 1
        max_it = state.get("max_iterations", MAX_ITERATIONS)
        note = f"\n\nThis is iteration {iteration} of {max_it}."
        if iteration == max_it:
            note += " It is the LAST iteration: if you call a tool now, you will not be able to react to its result in another step."
        try:
            response = llm_with_tools.invoke([SystemMessage(content=system_prompt + note)] + state["messages"])
        except Exception as e:  # primary AND fallback failed -> do not crash
            text = _llm_failure_message(e)
            # Do not persist SDK exception text: providers may include request details.
            log_iteration(iteration, "final_answer", reasoning=f"LLM error type: {type(e).__name__}", tool_output=text)
            return {"messages": [AIMessage(content=text)], "iteration": iteration,
                    "action": "final_answer", "final_answer": text}

        provider = (getattr(response, "response_metadata", {}) or {}).get("diabetes_provider")

        if getattr(response, "tool_calls", None):
            names = ", ".join(c["name"] for c in response.tool_calls)
            # the Tool Node logs the tool input/output of this iteration
            return {"messages": [response], "iteration": iteration, "action": names}

        text = _text(response.content).strip() or "I could not produce an answer. Please rephrase your question."
        if text.startswith(ASK_TAG):
            action, text = "ask_user", text[len(ASK_TAG):].strip()
        else:
            action = "final_answer"
        log_iteration(iteration, action, reasoning=f"provider={provider or 'unknown'}", tool_output=text)
        return {"messages": [AIMessage(content=text, response_metadata=getattr(response, "response_metadata", {}) or {})], "iteration": iteration,
                "action": action, "final_answer": text}
    return llm_node


# ---------------------------------------------------------------- Tool node
def tools_node(state):
    """Runs M5's tool_node (never raises) and stores each result in state["tool_results"]."""
    last = state["messages"][-1]
    calls = {c["id"]: c for c in getattr(last, "tool_calls", [])}
    try:
        out = tool_node(state)
    except Exception as e:  # last safety net: every tool call must get a ToolMessage
        out = {"messages": [ToolMessage(
            content=json.dumps({"status": "error", "message": f"Tool node failed: {e}"}),
            tool_call_id=cid, name=c["name"]) for cid, c in calls.items()]}
    records = []
    for m in out["messages"]:
        try:
            result = json.loads(m.content)
        except (TypeError, ValueError):
            result = {"raw": str(m.content)}
        records.append({"iteration": state.get("iteration", 0), "tool": m.name,
                        "input": calls.get(m.tool_call_id, {}).get("args"), "result": result})
    return {"messages": out["messages"], "tool_results": records}


# ---------------------------------------------------------------- limit node
def _fallback_summary(state):
    """Built WITHOUT the LLM (used if the LLM fails at the limit). Only repeats tool results."""
    lines = [f"I used all {state.get('max_iterations', MAX_ITERATIONS)} iterations. Here is what I found:"]
    ok = [r for r in state.get("tool_results", []) if r["result"].get("status") == "success"]
    bad = [r for r in state.get("tool_results", []) if r["result"].get("status") != "success"]
    for r in ok:
        lines.append(f"- {r['tool']}({json.dumps(r['input'], ensure_ascii=False)}): "
                     f"{json.dumps(r['result'], ensure_ascii=False)[:400]}...")
    if not ok:
        lines.append("- No tool returned usable results.")
    lines.append("Still unresolved:")
    for r in bad:
        lines.append(f"- {r['tool']} failed: {r['result'].get('message', 'unknown error')}")
    lines.append("- Your question may not be fully answered; please ask a narrower question or give the missing information.")
    lines.append("(Educational information only, not a medical diagnosis.)")
    return "\n".join(lines)


def make_limit_final_node(plain_llm, system_prompt):
    def limit_final_node(state):
        iteration = state.get("iteration", 0)
        response_metadata = {}
        instruction = (system_prompt + f"\n\nThe limit of {state.get('max_iterations', MAX_ITERATIONS)} iterations is used up. "
                       "Do NOT call any tool. Write the FINAL answer with two parts:\n"
                       "1) What I found - only facts from the tool results below, with their sources.\n"
                       "2) What is still unresolved - what you could not check or answer.\n"
                       "Never invent values or sources.\n\nTOOL RESULTS (JSON):\n"
                       + json.dumps(state.get("tool_results", []), ensure_ascii=False)[:12000])
        try:
            response = plain_llm.invoke([SystemMessage(content=instruction)] + state["messages"])
            response_metadata = getattr(response, "response_metadata", {}) or {}
            text = _text(response.content).strip()
            if getattr(response, "tool_calls", None) or not text:
                raise ValueError("no usable text")
        except Exception:
            text = _fallback_summary(state)
        log_iteration(iteration, "final_answer (iteration limit reached)", tool_output=text)
        return {"messages": [AIMessage(content=text, response_metadata=response_metadata)],
                "action": "limit_reached", "final_answer": text}
    return limit_final_node


# ---------------------------------------------------------------- conditional edges
def route_after_llm(state):
    """Tool call -> run the tool. Otherwise (answer or question) -> finish this turn (early stop)."""
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "end"


def route_after_tools(state):
    """Iterations left -> back to the LLM. Limit reached -> forced final answer."""
    if state.get("iteration", 0) >= state.get("max_iterations", MAX_ITERATIONS):
        return "limit_final"
    return "llm"
