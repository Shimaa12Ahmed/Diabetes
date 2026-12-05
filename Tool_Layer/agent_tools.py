# agent_tools.py
# Wraps the 3 functions as LangGraph/LangChain tools.
# The LLM reads each docstring to decide WHICH tool to call, so keep them clear.
# Every tool validates its input and NEVER raises: it returns {"status": "error", ...}.

import sys
from pathlib import Path

from langchain_core.tools import tool

ROOT = Path(__file__).resolve().parent.parent

# Switch per tool: True = mock, False = real. Change to False in Phase 2.
USE_MOCK_ML = True
USE_MOCK_VECTOR = True
USE_MOCK_GRAPH = False   # M3's tool is already on main

# ---- load the functions (mock or real) ----
from mock_tools import mock_predict_risk, mock_search_documents, mock_query_graph

if USE_MOCK_ML:
    _predict = mock_predict_risk
else:
    # TODO Phase 2: adjust to M1's real file/function name (see feature_schema.json)
    sys.path.insert(0, str(ROOT / "ML"))
    from ml_tool import predict_risk as _predict

if USE_MOCK_VECTOR:
    _search = mock_search_documents
else:
    # TODO Phase 2: adjust to M2's real file/function name
    sys.path.insert(0, str(ROOT / "ChromaDB"))
    from vector_tool import search_documents as _search

if USE_MOCK_GRAPH:
    _graph = mock_query_graph
else:
    # folder is named "Neo4j": add it to the path and import the file directly
    # (avoids any clash with the real "neo4j" python package)
    sys.path.insert(0, str(ROOT / "Neo4j"))
    from graph_tool import query_graph as _graph


def _error(message):
    return {"status": "error", "message": message}


def _check_number(name, value, low, high):
    """Return an error dict if value is not a number in [low, high], else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _error(f"{name} must be a number.")
    if not (low <= value <= high):
        return _error(f"{name}={value} is outside the valid range {low}-{high}.")
    return None


@tool
def predict_diabetes_risk(glucose: float, bmi: float, age: int,
                          blood_pressure: float) -> dict:
    """Predict a diabetes risk category (Low / Moderate / High) with a probability.
    Use ONLY when the user gave actual health measurements.
    glucose: fasting blood glucose in mg/dL (40-500).
    bmi: body mass index (10-70).
    age: age in years (1-120).
    blood_pressure: diastolic blood pressure in mmHg (40-250).
    If any value is missing, ask the user for it instead of guessing."""
    for name, value, low, high in [("glucose", glucose, 40, 500), ("bmi", bmi, 10, 70),
                                   ("age", age, 1, 120),
                                   ("blood_pressure", blood_pressure, 40, 250)]:
        err = _check_number(name, value, low, high)
        if err:
            return err
    try:
        return _predict(glucose, bmi, age, blood_pressure)
    except Exception as e:
        return _error(f"ML tool failed: {e}")


@tool
def search_documents(query: str, top_k: int = 3) -> dict:
    """Semantic search over diabetes health-education documents (prevention,
    screening, diet, exercise, risk factors). Returns passages with their source.
    Use for 'how do I...', 'what is recommended...', 'explain...' questions.
    query: a short natural-language question. top_k: number of passages (1-5)."""
    if not isinstance(query, str) or not query.strip():
        return _error("query must be a non-empty text.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= 5):
        return _error("top_k must be an integer between 1 and 5.")
    try:
        return _search(query.strip(), top_k)
    except Exception as e:
        return _error(f"Vector search failed: {e}")


@tool
def query_graph(entity_name: str) -> dict:
    """Look up ONE entity in the diabetes knowledge graph and return all its
    relationships. Entity types: Condition (Type 1 Diabetes, Type 2 Diabetes,
    Prediabetes, Gestational Diabetes), Symptom (e.g. Excessive Thirst, Fatigue),
    RiskFactor (e.g. Smoking, Physical Inactivity), Test (e.g. HbA1c Test,
    Fasting Plasma Glucose Test). Use for 'which symptoms/risk factors/tests are
    linked to X'. If the name is not found, the result lists available_names:
    retry with one of them."""
    if not isinstance(entity_name, str) or not entity_name.strip():
        return _error("entity_name must be a non-empty text.")
    try:
        return _graph(entity_name.strip())
    except Exception as e:
        return _error(f"Graph tool failed: {e}")


ALL_TOOLS = [predict_diabetes_risk, search_documents, query_graph]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}


# Run directly to test the tools alone (this also makes the "error handled" log):
#   python agent_tools.py
if __name__ == "__main__":
    import json
    tests = [
        (predict_diabetes_risk, {"glucose": 130, "bmi": 31, "age": 45, "blood_pressure": 85}),
        (predict_diabetes_risk, {"glucose": -5, "bmi": 31, "age": 45, "blood_pressure": 85}),  # error
        (search_documents, {"query": "how to prevent type 2 diabetes"}),
        (search_documents, {"query": "   "}),                                                  # error
        (query_graph, {"entity_name": "Type 2 Diabetes"}),
        (query_graph, {"entity_name": "Cancer"}),                                              # error
    ]
    for t, args in tests:
        print("=" * 60)
        print(t.name, args)
        print(json.dumps(t.invoke(args), indent=2, ensure_ascii=False)[:800])