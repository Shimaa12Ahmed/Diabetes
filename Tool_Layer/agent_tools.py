# agent_tools.py
# Wraps the 3 real tools as LangGraph/LangChain tools.
# The LLM reads each docstring to decide WHICH tool to call, so keep them clear.
# Teammates' functions return different formats, so each wrapper:
#   1) validates the input, 2) calls the teammate's function,
#   3) converts the result to ONE common format: {"status": "success"/"error", ...}
# Every tool NEVER raises: problems become {"status": "error", "message": ...}.

import importlib
import sys
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool

ROOT = Path(__file__).resolve().parent.parent


def _find_dir(name):
    """Find a folder in the repo root ignoring upper/lower case."""
    for p in ROOT.iterdir():
        if p.is_dir() and p.name.lower() == name.lower():
            return p
    return ROOT / name


def _load_function(folder, module_name, function_name):
    """Import a teammate's function the first time it is used.
    If the import fails (missing library, missing model file...), the tool
    returns an error JSON instead of crashing the whole agent at startup."""
    path = str(_find_dir(folder))
    if path not in sys.path:
        sys.path.insert(0, path)
    module = importlib.import_module(module_name)
    return getattr(module, function_name)


def _error(message):
    return {"status": "error", "message": message}


def _check_number(name, value, low, high):
    """Return an error dict if value is not a number in [low, high], else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _error(f"{name} must be a number.")
    if not (low <= value <= high):
        return _error(f"{name}={value} is outside the valid range {low}-{high}.")
    return None


# (tool argument, M1 feature name, min, max)
ML_FIELDS = [
    ("pregnancies", "Pregnancies", 0, 20),
    ("glucose", "Glucose", 40, 500),
    ("blood_pressure", "BloodPressure", 30, 250),
    ("skin_thickness", "SkinThickness", 0, 100),
    ("insulin", "Insulin", 0, 900),
    ("bmi", "BMI", 10, 70),
    ("diabetes_pedigree_function", "DiabetesPedigreeFunction", 0, 3),
    ("age", "Age", 1, 120),
]


@tool
def predict_diabetes_risk(pregnancies: int, glucose: float, blood_pressure: float,
                          skin_thickness: float, insulin: float, bmi: float,
                          diabetes_pedigree_function: float, age: int) -> dict:
    """Predict a diabetes risk level (Low / Moderate / High) with a probability,
    using a trained ML model. Use ONLY when the user gave real health measurements.
    ALL 8 values are required; if any is missing, ask the user for it. Never guess.
    pregnancies: number of pregnancies (0-20).
    glucose: plasma glucose in mg/dL (40-500).
    blood_pressure: diastolic blood pressure in mmHg (30-250).
    skin_thickness: triceps skinfold thickness in mm (0-100).
    insulin: 2-hour serum insulin in mu U/ml (0-900).
    bmi: body mass index (10-70).
    diabetes_pedigree_function: family-history score (0-3).
    age: age in years (1-120)."""
    args = {
        "pregnancies": pregnancies, "glucose": glucose,
        "blood_pressure": blood_pressure, "skin_thickness": skin_thickness,
        "insulin": insulin, "bmi": bmi,
        "diabetes_pedigree_function": diabetes_pedigree_function, "age": age,
    }
    patient = {}
    for arg, feature, low, high in ML_FIELDS:
        err = _check_number(arg, args[arg], low, high)
        if err:
            return err
        patient[feature] = args[arg]
    try:
        predict = _load_function("data", "ml_tool", "predict_diabetes_risk")
        result = predict(patient)
    except Exception as e:  # M1's function raises on bad input / model problems
        return _error(f"ML tool failed: {e}")
    return {
        "status": "success",
        "risk_level": result["risk_level"],
        "probability": result["probability"],
        "predicted_class": "Positive" if result["prediction"] == 1 else "Negative",
        "inputs": patient,
        "note": "Educational risk estimate from an ML model, not a medical diagnosis.",
        "source": "ML model (Balanced XGBoost)",
    }


@tool
def search_documents(query: str, top_k: int = 3, topic: Optional[str] = None) -> dict:
    """Semantic search over diabetes health-education documents (what diabetes is,
    types, symptoms, risk factors, prevention, screening, tests, complications).
    Returns passages with their source. Use for 'what is...', 'how can I prevent...',
    'explain...' questions. If the result has count 0, say no relevant information
    was found; do NOT answer from your own knowledge.
    query: a short natural-language question.
    top_k: number of passages (1-5).
    topic: optional filter, e.g. 'risk_factors', 'symptoms', 'prevention',
    'diagnostic_tests'. Leave empty unless you are sure."""
    if not isinstance(query, str) or not query.strip():
        return _error("query must be a non-empty text.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= 5):
        return _error("top_k must be an integer between 1 and 5.")
    if topic is not None and not isinstance(topic, str):
        return _error("topic must be text or empty.")
    topic = (topic or "").strip() or None
    try:
        search = _load_function("ChromaDB", "vector_tool", "search_diabetes_knowledge")
        raw = search(query.strip(), top_k=top_k, topic=topic)
    except Exception as e:
        return _error(f"Vector search failed: {e}")

    if not raw.get("success"):  # M2 format: {"success", "data", "error": {...}}
        err = raw.get("error") or {}
        return _error(f"{err.get('code', 'ERROR')}: {err.get('message', 'unknown error')}")

    data = raw["data"]
    keys = ("text", "source", "title", "organization", "topic", "distance")
    out = {
        "status": "success",
        "query": data["query"],
        "count": data["count"],
        "results": [{k: r.get(k) for k in keys} for r in data["results"]],
        "source": "ChromaDB diabetes education documents",
    }
    if "note" in data:
        out["note"] = data["note"]
    return out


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
        graph = _load_function("Neo4j", "graph_tool", "query_graph")
        return graph(entity_name.strip())
    except Exception as e:
        return _error(f"Graph tool failed: {e}")


ALL_TOOLS = [predict_diabetes_risk, search_documents, query_graph]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}


# Run directly to test the 3 real tools alone:  python agent_tools.py
if __name__ == "__main__":
    import json
    PATIENT = {"pregnancies": 2, "glucose": 148, "blood_pressure": 72,
               "skin_thickness": 35, "insulin": 0, "bmi": 33.6,
               "diabetes_pedigree_function": 0.627, "age": 50}
    tests = [
        (predict_diabetes_risk, PATIENT),
        (predict_diabetes_risk, {**PATIENT, "glucose": -5}),                    # error
        (search_documents, {"query": "how to prevent type 2 diabetes"}),
        (search_documents, {"query": "   "}),                                    # error
        (search_documents, {"query": "symptoms", "topic": "not_a_topic"}),       # error
        (query_graph, {"entity_name": "Type 2 Diabetes"}),
        (query_graph, {"entity_name": "Cancer"}),                                # error
    ]
    for t, a in tests:
        print("=" * 60)
        print(t.name, a)
        print(json.dumps(t.invoke(a), indent=2, ensure_ascii=False)[:700])