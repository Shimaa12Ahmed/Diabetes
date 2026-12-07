"""Terminal CLI chat interface for the Diabetes Risk Assessment Assistant (Member 6)."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
AGENT_DIR = PROJECT_ROOT / "Agent"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from graph import get_default_graph, run_agent  # noqa: E402


DISCLAIMER = (
    "Educational Use Only: This assistant provides educational diabetes risk "
    "estimates and general health information, NOT medical diagnosis or treatment."
)

HELP_TEXT = (
    "Commands:\n"
    "  /help   Show this help message\n"
    "  /reset  Start a new conversation session\n"
    "  exit    Exit the application (or 'quit')"
)


def _format_header(session_id: str) -> str:
    return "\n".join(
        [
            "=" * 68,
            "Diabetes Risk Assessment Assistant (LangGraph CLI)",
            DISCLAIMER,
            f"Session ID: {session_id}",
            "Type your question, '/help' for commands, or 'exit' / 'quit' to stop.",
            "=" * 68,
        ]
    )


def _format_response(result: dict[str, Any]) -> str:
    action = result.get("action") or "final_answer"
    iterations = result.get("iterations", 0)
    answer = (result.get("answer") or "").strip()
    if not answer:
        answer = "No response was generated. Please try rephrasing your question."

    if action == "ask_user":
        label = f"Assistant (needs info, {iterations}/5 iter)"
    elif action == "limit_reached":
        label = f"Assistant (iteration limit {iterations}/5 reached)"
    elif action == "error":
        label = "Assistant (error)"
    else:
        label = f"Assistant ({iterations}/5 iter)"
    return f"\n{label}:\n{answer}"


def run_cli() -> int:
    """Run the interactive terminal loop connected to Member 4's LangGraph agent."""
    session_id = str(uuid.uuid4())[:8]
    print(_format_header(session_id))

    try:
        graph = get_default_graph()
    except Exception as exc:
        print(
            f"\n[Configuration Error] Could not initialize LLM/Agent: {exc}\n"
            "Check your .env file against .env.example and verify your API keys."
        )
        return 1

    history: list[Any] = []

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended. Goodbye.")
            break

        if not user_input:
            print("Please enter a question, or type 'exit' to quit.")
            continue

        cmd = user_input.lower()
        if cmd in {"exit", "quit", "/exit", "/quit"}:
            print("Goodbye.")
            break
        if cmd == "/help":
            print(HELP_TEXT)
            continue
        if cmd in {"/reset", "/clear"}:
            history = []
            session_id = str(uuid.uuid4())[:8]
            print(f"Conversation reset. New Session ID: {session_id}")
            continue

        try:
            result = run_agent(user_input, history=history, graph=graph)
        except Exception as exc:
            print(f"\n[Runtime Error] Could not process request ({type(exc).__name__}): {exc}")
            continue

        if result.get("action") != "error":
            history = result.get("messages", history)

        print(_format_response(result))

    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
