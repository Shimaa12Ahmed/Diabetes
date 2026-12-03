"""Build and test the vector tool; save a reproducible standalone run log.

Every check is really evaluated: the final STATUS line is computed, not hard-coded.
The log is written even if something fails, so you can see what went wrong.
"""

from datetime import datetime, timezone
from pathlib import Path
import json
import sys

from build_vectordb import build_database
from vector_tool import search_diabetes_knowledge, clear_cache

PROJECT_DIR = Path(__file__).resolve().parent
LOG_PATH = PROJECT_DIR / "standalone_run.log"


def main() -> int:
    lines = [
        "Diabetes ChromaDB Vector Tool - Standalone Run",
        f"UTC time: {datetime.now(timezone.utc).isoformat()}",
        "-" * 55,
    ]
    checks = []  # (passed, name, detail)

    def check(passed: bool, name: str, detail: str = "") -> None:
        checks.append((bool(passed), name, detail))

    try:
        build_result = build_database()
        clear_cache()
        lines += ["BUILD RESULT:", json.dumps(build_result, indent=2, ensure_ascii=False)]
        check(build_result["collection_count"] == build_result["chunks_indexed"],
              "DB chunk count matches source_docs")

        # 1) Relevance: the right topic must appear among the top results.
        relevance_tests = [
            ("risk_factors", "Does having a parent with diabetes increase type 2 diabetes risk?"),
            ("symptoms", "What symptoms can be associated with diabetes?"),
            ("diagnostic_tests", "What does an A1C test measure?"),
        ]
        for expected_topic, question in relevance_tests:
            result = search_diabetes_knowledge(question, top_k=3)
            lines += ["", f"QUERY: {question}", "RESULT:",
                      json.dumps(result, indent=2, ensure_ascii=False)]
            topics = [r["topic"] for r in (result["data"] or {}).get("results", [])]
            check(result["success"] and expected_topic in topics,
                  f"relevance: '{expected_topic}' retrieved", f"topics returned: {topics}")

        # 2) Topic filter: every result must belong to the requested topic.
        #    (max_distance=None so this test checks ONLY the filter, not relevance)
        res = search_diabetes_knowledge("How can I prevent type 2 diabetes?", top_k=5,
                                        topic="prevention", max_distance=None)
        topics = [r["topic"] for r in (res["data"] or {}).get("results", [])]
        check(res["success"] and topics and all(t == "prevention" for t in topics),
              "topic filter returns only 'prevention'", f"topics returned: {topics}")

        # 3) Off-topic question must NOT return passages (relevance threshold).
        res = search_diabetes_knowledge("What is the capital of France?", top_k=3)
        count = (res["data"] or {}).get("count")
        check(res["success"] and count == 0, "off-topic query returns 0 passages",
              f"count={count} (if this fails, lower DEFAULT_MAX_DISTANCE)")

        # 4) Error handling: expected error codes.
        error_tests = [
            ("empty query", dict(query="   "), "INVALID_QUERY"),
            ("non-string query", dict(query=None), "INVALID_QUERY"),
            ("top_k = 0", dict(query="diabetes", top_k=0), "INVALID_TOP_K"),
            ("top_k = True", dict(query="diabetes", top_k=True), "INVALID_TOP_K"),
            ("top_k = 11", dict(query="diabetes", top_k=11), "INVALID_TOP_K"),
            ("unknown topic", dict(query="diabetes", topic="symptom"), "INVALID_TOPIC"),
            ("bad max_distance", dict(query="diabetes", max_distance=-1), "INVALID_MAX_DISTANCE"),
        ]
        lines += ["", "ERROR-HANDLING CASES:"]
        for name, kwargs, expected_code in error_tests:
            res = search_diabetes_knowledge(**kwargs)
            code = (res["error"] or {}).get("code")
            lines.append(f"  {name}: {code}")
            check(not res["success"] and code == expected_code,
                  f"error handling: {name} -> {expected_code}", f"got {code}")

        # 5) Output must be JSON-serializable (the tool layer relies on this).
        try:
            json.dumps(search_diabetes_knowledge("What is diabetes?"))
            check(True, "result is JSON-serializable")
        except TypeError as exc:
            check(False, "result is JSON-serializable", str(exc))

    except Exception as exc:  # the run itself crashed: record it instead of hiding it
        check(False, "run completed without exception", f"{type(exc).__name__}: {exc}")

    lines += ["", "CHECKS:"]
    for passed, name, detail in checks:
        lines.append(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    all_ok = all(p for p, _, _ in checks)
    lines += ["", "STATUS: ALL STANDALONE CHECKS PASSED" if all_ok
              else "STATUS: SOME CHECKS FAILED - see the FAIL lines above"]

    LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved log to: {LOG_PATH}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
