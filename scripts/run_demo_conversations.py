"""Run the six synthetic scenarios through the configured LangGraph agent.

Each run gets new timestamped logs. Existing demo results are never overwritten.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = PROJECT_ROOT / "Agent"
TOOL_LAYER_DIR = PROJECT_ROOT / "Tool_Layer"

for path in (str(PROJECT_ROOT), str(AGENT_DIR), str(TOOL_LAYER_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import iteration_logger  # noqa: E402
from graph import get_default_graph, run_agent  # noqa: E402

LOG_DIR = PROJECT_ROOT / "logs"

SCENARIOS = [
    {
        "id": "1_ml_classification",
        "title": "Scenario 1: ML Classification (All 8 Synthetic Measurements Provided)",
        "turns": [
            (
                "Please estimate my diabetes risk using these synthetic measurements: "
                "pregnancies=2, glucose=148, blood_pressure=72, skin_thickness=35, "
                "insulin=0, bmi=33.6, diabetes_pedigree_function=0.627, age=50."
            )
        ],
    },
    {
        "id": "2_chromadb_retrieval",
        "title": "Scenario 2: ChromaDB Document Retrieval",
        "turns": [
            "What does an A1C test measure and what are the standard prediabetes and diabetes ranges?"
        ],
    },
    {
        "id": "3_neo4j_graph",
        "title": "Scenario 3: Neo4j Knowledge Graph Query",
        "turns": [
            "Using the diabetes knowledge graph, which symptoms, risk factors, and tests are linked to Prediabetes?"
        ],
    },
    {
        "id": "4_multi_tool",
        "title": "Scenario 4: Multi-Tool Synthesis",
        "turns": [
            (
                "Estimate diabetes risk for synthetic profile pregnancies=1, glucose=118, "
                "blood_pressure=76, skin_thickness=24, insulin=85, bmi=29.5, "
                "diabetes_pedigree_function=0.42, age=42, check the knowledge graph for "
                "Type 2 Diabetes symptoms, and find prevention advice from the education documents."
            )
        ],
    },
    {
        "id": "5_missing_information",
        "title": "Scenario 5: Missing Information -> Ask User -> Multi-Turn Follow-up",
        "turns": [
            "Can you estimate my diabetes risk? My glucose is 135 and my age is 44.",
            (
                "Here are the remaining synthetic values: pregnancies=1, blood_pressure=78, "
                "skin_thickness=28, insulin=110, bmi=30.2, diabetes_pedigree_function=0.48."
            ),
        ],
    },
    {
        "id": "6_tool_failure_invalid_input",
        "title": "Scenario 6: Invalid Input / Tool Error Handling",
        "turns": [
            (
                "Estimate diabetes risk for pregnancies=2, glucose=900, blood_pressure=72, "
                "skin_thickness=35, insulin=0, bmi=33.6, diabetes_pedigree_function=0.627, age=50."
            )
        ],
    },
]


def main() -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    iter_log_path = LOG_DIR / f"demo_iteration_{run_id}.log"
    convo_log_path = LOG_DIR / f"demo_conversations_{run_id}.log"

    lines: list[str] = [
        "Diabetes Risk Assessment Assistant - Genuine Demo Conversation Log",
        f"Run Timestamp : {datetime.now().isoformat(timespec='seconds')}",
        f"Primary Env   : PRIMARY_PROVIDER={os.getenv('PRIMARY_PROVIDER', 'groq')} "
        f"(GROQ_API_KEY set={bool((os.getenv('GROQ_API_KEY') or '').strip())})",
        f"Fallback Env  : FALLBACK_PROVIDER={os.getenv('FALLBACK_PROVIDER', 'gemini')} "
        f"(GOOGLE_API_KEY set={bool((os.getenv('GOOGLE_API_KEY') or os.getenv('GEMINI_API_KEY') or '').strip())})",
        "=" * 76,
    ]

    try:
        graph = get_default_graph()
    except Exception as exc:
        msg = f"BLOCKED: Could not initialize graph ({type(exc).__name__}: {exc})"
        lines.append(msg)
        print(msg)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        convo_log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved preflight result to {convo_log_path}")
        return 1

    # Each completed run receives separate files; historical results stay intact.
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    iteration_logger.LOG_DIR = str(LOG_DIR)
    iteration_logger.LOG_FILE = str(iter_log_path)
    iter_log_path.write_text("", encoding="utf-8")

    for scenario in SCENARIOS:
        lines.append("")
        lines.append(f"### {scenario['title']}")
        lines.append("-" * 76)
        history = []

        for turn_idx, user_input in enumerate(scenario["turns"], start=1):
            result = run_agent(user_input, history=history, graph=graph)
            if result.get("action") != "error":
                history = result.get("messages", history)

            lines.append(f"[Turn {turn_idx}]")
            lines.append(f"User Input        : {user_input}")
            lines.append(f"Iterations Used   : {result.get('iterations', 0)} / 5")
            lines.append(f"Selected Action   : {result.get('action')}")
            providers = result.get("providers") or ["unreported by provider response"]
            lines.append(f"Selected Provider : {', '.join(providers)}")

            tool_results = result.get("tool_results") or []
            if not tool_results:
                lines.append("Selected Tool     : None (no tool executed in this turn)")
            else:
                lines.append(
                    "Selected Tools    : "
                    + ", ".join(dict.fromkeys(tr.get("tool", "unknown") for tr in tool_results))
                )
                for step_idx, tr in enumerate(tool_results, start=1):
                    lines.append(
                        f"Tool Call #{step_idx}      : iteration={tr.get('iteration')}, "
                        f"tool={tr.get('tool')}"
                    )
                    lines.append(
                        f"  Tool Input      : {json.dumps(tr.get('input'), ensure_ascii=False)}"
                    )
                    lines.append(
                        f"  Tool Output     : {json.dumps(tr.get('result'), ensure_ascii=False)}"
                    )

            failed_tools = [
                tr for tr in tool_results
                if (tr.get("result") or {}).get("status") != "success"
            ]
            if result.get("action") == "error":
                status = "failure"
            elif scenario["id"] == "6_tool_failure_invalid_input" and failed_tools:
                status = "success (expected input validation error handled)"
            elif failed_tools:
                status = "partial (one or more tool calls failed)"
            elif result.get("action") in {"final_answer", "ask_user", "limit_reached"} and result.get("answer"):
                status = "success"
            else:
                status = "failure"
            lines.append(f"Execution Status  : {status}")

            lines.append("Final Response    :")
            lines.append(str(result.get("answer") or ""))
            lines.append("-" * 76)

    convo_log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved conversation log to {convo_log_path}")
    print(f"Saved iteration log to {iter_log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
