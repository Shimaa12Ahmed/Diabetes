# tool_node.py
# The Tool Node of the LangGraph graph.
# It reads the tool calls from the LLM's last message, runs each tool,
# logs the iteration, and returns the results to the LLM as JSON ToolMessages.
# It never crashes: unknown tools, bad arguments and tool errors become error JSON.

import json

from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from agent_tools import TOOLS_BY_NAME
from iteration_logger import log_iteration


def tool_node(state):
    """state must contain "messages" and (from M4) an "iteration" counter."""
    last_message = state["messages"][-1]
    iteration = state.get("iteration", 0)
    outputs = []

    for call in getattr(last_message, "tool_calls", []):
        name, args = call["name"], call["args"]
        tool = TOOLS_BY_NAME.get(name)

        if tool is None:
            result = {"status": "error", "message": f"Unknown tool '{name}'.",
                      "available_tools": list(TOOLS_BY_NAME)}
        else:
            try:
                result = tool.invoke(args)
            except ValidationError as e:  # missing / wrong-type arguments
                problems = [f"{'.'.join(map(str, err['loc']))}: {err['msg']}"
                            for err in e.errors()]
                result = {"status": "error",
                          "message": "Invalid or missing arguments: " + "; ".join(problems)}
            except Exception as e:
                result = {"status": "error", "message": f"Tool call failed: {e}"}

        log_iteration(iteration, action=name, tool_input=args, tool_output=result)

        outputs.append(ToolMessage(
            content=json.dumps(result, ensure_ascii=False),
            tool_call_id=call["id"],
            name=name,
        ))

    return {"messages": outputs}