# iteration_logger.py
# Logs every agent iteration: number, short reasoning (optional), action,
# tool input, tool output. Prints to the console and appends to a log file.

import json
import os
from datetime import datetime

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
LOG_FILE = os.path.join(LOG_DIR, "iteration_log.txt")


def log_iteration(iteration, action, tool_input=None, tool_output=None, reasoning=None):
    """action: tool name, 'ask_user' or 'final_answer'."""
    os.makedirs(LOG_DIR, exist_ok=True)
    lines = [
        "=" * 60,
        f"time      : {datetime.now().isoformat(timespec='seconds')}",
        f"iteration : {iteration}",
    ]
    if reasoning:
        lines.append(f"reasoning : {reasoning}")
    lines.append(f"action    : {action}")
    if tool_input is not None:
        lines.append(f"input     : {json.dumps(tool_input, ensure_ascii=False)}")
    if tool_output is not None:
        lines.append(f"output    : {json.dumps(tool_output, ensure_ascii=False)}")
    text = "\n".join(lines)

    print(text)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(text + "\n")