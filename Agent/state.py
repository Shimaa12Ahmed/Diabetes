# state.py  (Member 4)
# The shared state of the LangGraph graph.
# It stores: the messages, every tool result, and the iteration counter.

import operator
from typing import Annotated, Any, Dict, List, Optional

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

MAX_ITERATIONS = 5  # hard limit required by the project


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]            # whole conversation (LLM + tool messages)
    iteration: int                                     # iterations used in THIS user turn (0..5)
    max_iterations: int                                # limit (5)
    tool_results: Annotated[List[Dict[str, Any]], operator.add]  # {"iteration","tool","input","result"}
    action: str                                        # last action: tool name(s) / ask_user / final_answer / limit_reached
    final_answer: Optional[str]                        # set when the turn ends


def new_state(history, user_input, max_iterations=MAX_ITERATIONS):
    """State for ONE user turn. The iteration counter starts again at 0 every turn;
    `history` (old messages) is kept so the user can answer a question the agent asked."""
    return {
        "messages": list(history or []) + [("user", user_input)],
        "iteration": 0,
        "max_iterations": max_iterations,
        "tool_results": [],
        "action": "",
        "final_answer": None,
    }