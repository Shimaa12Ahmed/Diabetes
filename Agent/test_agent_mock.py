# test_agent_mock.py  (Member 4)
# Tests the agent core with MOCK tools (M5's mock_tools.py) and a SCRIPTED fake LLM,
# so it runs without API keys, Neo4j, ChromaDB or the ML model.
# Run:  python test_agent_mock.py | tee run_log_mock_tools.txt

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "Tool_Layer"))

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

import agent_tools
import mock_tools
import iteration_logger

# keep the test logs separate from the real iteration log
iteration_logger.LOG_FILE = str(HERE / "logs" / "iteration_log_mock.txt")
os.makedirs(HERE / "logs", exist_ok=True)
open(iteration_logger.LOG_FILE, "w").close()

from graph import build_graph, export_graph_structure, run_agent  # noqa: E402


# ---- mock tools with the SAME names / arguments as the real ones
@tool
def predict_diabetes_risk(pregnancies: int, glucose: float, blood_pressure: float, skin_thickness: float,
                          insulin: float, bmi: float, diabetes_pedigree_function: float, age: int) -> dict:
    """mock"""
    r = mock_tools.mock_predict_risk(glucose, bmi, age, blood_pressure)
    return {**r, "risk_level": r["risk_category"]}


@tool
def search_documents(query: str, top_k: int = 3) -> dict:
    """mock"""
    return mock_tools.mock_search_documents(query, top_k)


@tool
def query_graph(entity_name: str) -> dict:
    """mock"""
    return mock_tools.mock_query_graph(entity_name)


for t in (predict_diabetes_risk, search_documents, query_graph):
    agent_tools.TOOLS_BY_NAME[t.name] = t


# ---- scripted fake LLM: returns the prepared messages one by one (an Exception item is raised)
class ScriptedLLM:
    def __init__(self, script, name="fake"):
        self.script, self.name, self.calls = list(script), name, 0

    def bind_tools(self, tools):
        return RunnableLambda(self._invoke)

    def invoke(self, messages):          # plain (no tools) use, e.g. the limit_final node
        return self._invoke(messages)

    def with_fallbacks(self, others, **kwargs):
        return RunnableLambda(self._invoke).with_fallbacks(
            [RunnableLambda(o._invoke) for o in others], **kwargs
        )

    def _invoke(self, _messages):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def call(name, cid, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "id": cid, "args": args}])


PATIENT = dict(pregnancies=2, glucose=148, blood_pressure=72, skin_thickness=35, insulin=0,
               bmi=33.6, diabetes_pedigree_function=0.627, age=50)


def show(title, res):
    print("\n" + "#" * 70 + f"\n# {title}\n" + "#" * 70)
    print(f">>> ANSWER ({res['action']}, iterations used: {res['iterations']}):\n{res['answer']}")


def check(cond, msg):
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        sys.exit(1)


# 1) early stop: simple answer, no tool, 1 iteration
llm = ScriptedLLM([AIMessage(content="Hello! I can explain diabetes risk factors, symptoms, tests and estimate risk.")])
r = run_agent("hi", graph=build_graph(llm))
show("1) Early stop: no tool needed", r)
check(r["iterations"] == 1 and r["action"] == "final_answer" and not r["tool_results"], "stopped after 1 iteration, no tools")

# 2) missing information -> ask the user -> user answers -> prediction (conversation continues)
llm = ScriptedLLM([
    AIMessage(content="[ASK_USER] I need all 8 measurements (pregnancies, glucose, blood pressure, skin thickness, insulin, BMI, pedigree function, age). What are they?"),
    call("predict_diabetes_risk", "c1", **PATIENT),
    AIMessage(content="The ML model estimates a High risk (probability 0.85). This is an educational estimate, not a diagnosis."),
])
g = build_graph(llm)
r1 = run_agent("My glucose is 148, what is my diabetes risk?", graph=g)
show("2a) Missing information -> ask the user", r1)
check(r1["action"] == "ask_user" and r1["iterations"] == 1, "agent asked the user instead of guessing")
r2 = run_agent("pregnancies 2, bp 72, skin 35, insulin 0, bmi 33.6, pedigree 0.627, age 50", history=r1["messages"], graph=g)
show("2b) User answers -> ML tool -> final answer", r2)
check(r2["iterations"] == 2 and r2["tool_results"][0]["tool"] == "predict_diabetes_risk", "history kept, counter restarted, tool used")

# 3) dynamic chain: graph -> vector search -> answer (3 iterations, stops early, not 5)
llm = ScriptedLLM([
    call("query_graph", "c1", entity_name="Type 2 Diabetes"),
    call("search_documents", "c2", query="how to prevent type 2 diabetes", top_k=2),
    AIMessage(content="Type 2 diabetes is linked to Fatigue and diagnosed by the HbA1c Test (graph). Documents say regular physical activity lowers the risk (mock_doc_1.pdf)."),
])
r = run_agent("What are the symptoms of type 2 diabetes and how can I prevent it?", graph=build_graph(llm))
show("3) Several tools, decided step by step, stops early", r)
check(r["iterations"] == 3 and len(r["tool_results"]) == 2, "3 iterations (not 5 fixed calls)")

# 4) tool errors: bad value, unknown entity, unknown tool -> agent recovers, no crash
llm = ScriptedLLM([
    call("predict_diabetes_risk", "c1", **{**PATIENT, "glucose": 5}),  # still valid for the mock, so use missing args next
    call("predict_diabetes_risk", "c2", glucose=130),                  # missing arguments -> error JSON
    call("query_graph", "c3", entity_name="Cancer"),                   # not in graph -> error + available_names
    call("fake_tool", "c4"),                                           # unknown tool -> error JSON
    AIMessage(content="Some tool calls failed (missing values, unknown entity). I could not complete the estimate; please give all 8 values."),
])
r = run_agent("test errors", graph=build_graph(llm))
show("4) Tool errors handled without crashing", r)
errs = [x for x in r["tool_results"] if x["result"].get("status") == "error"]
check(len(errs) == 3 and r["action"] == "final_answer", "3 error results were passed back to the LLM, agent finished normally")

# 5) iteration limit: LLM never stops -> forced final answer with found / unresolved
llm = ScriptedLLM([call("query_graph", f"c{i}", entity_name="Type 2 Diabetes" if i % 2 else "Unknown Thing")
                   for i in range(1, 6)] + [AIMessage(content="WHAT I FOUND: Type 2 Diabetes is linked to Fatigue (graph). STILL UNRESOLVED: 'Unknown Thing' was not found.")])
r = run_agent("tell me everything", graph=build_graph(llm))
show("5) Iteration limit reached -> forced final answer", r)
check(r["iterations"] == 5 and r["action"] == "limit_reached" and len(r["tool_results"]) == 5, "stopped at exactly 5 iterations")

# 5b) limit reached AND the LLM fails in the summary -> deterministic summary built from tool results
llm = ScriptedLLM([call("query_graph", f"c{i}", entity_name="Type 2 Diabetes") for i in range(1, 6)] + [RuntimeError("down")])
r = run_agent("tell me everything", graph=build_graph(llm))
show("5b) Limit reached + LLM failure -> summary from tool results", r)
check(r["action"] == "limit_reached" and "Still unresolved" in r["answer"], "final answer built without the LLM")

# 6) primary LLM fails -> fallback LLM answers
primary = ScriptedLLM([ConnectionError("simulated provider connection failure")], "primary")
fallback = ScriptedLLM([AIMessage(content="Answer from the FALLBACK model.")], "fallback")
r = run_agent("hi", graph=build_graph(primary, fallback))
show("6) Primary LLM down -> fallback LLM", r)
check(primary.calls == 1 and fallback.calls == 1 and "FALLBACK" in r["answer"], "fallback used")

# 7) transient primary failure triggers fallback; both providers fail -> graceful message
primary = ScriptedLLM([ConnectionError("simulated primary outage")], "primary")
fallback = ScriptedLLM([ConnectionError("simulated fallback outage")], "fallback")
r = run_agent("hi", graph=build_graph(primary, fallback))
show("7) Both LLMs down -> graceful message", r)
check(primary.calls == 1 and fallback.calls == 1 and "unavailable" in r["answer"], "fallback attempted; no crash")

# 8) invalid user input
r = run_agent("   ", graph=build_graph(ScriptedLLM([])))
show("8) Empty input", r)
check(r["iterations"] == 0, "handled before calling the LLM")

export_graph_structure(build_graph(ScriptedLLM([])), str(HERE / "graph_structure.mmd"))
print("\nALL TESTS PASSED. Graph structure written to graph_structure.mmd")
