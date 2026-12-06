# try_agent.py - tiny chat loop to test the agent core with the REAL LLMs (until M6's main.py exists).
# Run from the repo root:  python Agent/try_agent.py
# Type 'quit' to stop. Iteration logs are printed and saved to Tool_Layer/logs/iteration_log.txt

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph import run_agent  # noqa: E402

history = []
print("Diabetes assistant (educational only). Type 'quit' to exit.")
while True:
    text = input("\nYou: ")
    if text.strip().lower() in ("quit", "exit"):
        break
    res = run_agent(text, history=history)
    history = res["messages"]
    print(f"\nAssistant [{res['action']}, {res['iterations']} iteration(s)]: {res['answer']}")
