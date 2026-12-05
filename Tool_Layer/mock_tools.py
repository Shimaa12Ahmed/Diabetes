# mock_tools.py
# Fake versions of the 3 tools. They return fixed data in the SAME JSON format
# as the real tools: {"status": "success", ...} or {"status": "error", "message": ...}


def mock_predict_risk(glucose, bmi, age, blood_pressure):
    """Fake ML tool: simple rule on glucose, just to return a category."""
    if glucose >= 126:
        category, prob = "High", 0.85
    elif glucose >= 100:
        category, prob = "Moderate", 0.55
    else:
        category, prob = "Low", 0.15
    return {
        "status": "success",
        "risk_category": category,
        "probability": prob,
        "inputs": {"glucose": glucose, "bmi": bmi, "age": age,
                   "blood_pressure": blood_pressure},
        "source": "MOCK ML model",
    }


def mock_search_documents(query, top_k=3):
    """Fake ChromaDB tool: returns fixed passages with a source."""
    passages = [
        {"text": "Regular physical activity helps lower the risk of type 2 diabetes.",
         "source": "mock_doc_1.pdf"},
        {"text": "Adults over 35 should be screened for diabetes every 3 years.",
         "source": "mock_doc_2.pdf"},
        {"text": "A balanced diet low in added sugar helps control blood glucose.",
         "source": "mock_doc_3.pdf"},
    ]
    return {"status": "success", "query": query,
            "passages": passages[:top_k], "source": "MOCK vector DB"}


def mock_query_graph(entity_name):
    """Fake Neo4j tool: one fixed entity, anything else -> error."""
    if entity_name.strip().lower() == "type 2 diabetes":
        return {
            "status": "success",
            "entity": "Type 2 Diabetes",
            "type": "Condition",
            "description": "MOCK description.",
            "relationships": [
                {"from": "Type 2 Diabetes", "relation": "HAS_SYMPTOM",
                 "to": "Fatigue", "other_type": "Symptom",
                 "other_description": "Feeling very tired and weak."},
                {"from": "Type 2 Diabetes", "relation": "DIAGNOSED_BY",
                 "to": "HbA1c Test", "other_type": "Test",
                 "other_description": "Average blood sugar over 2-3 months."},
            ],
            "source": "MOCK graph",
        }
    return {"status": "error",
            "message": f"'{entity_name}' was not found in the graph.",
            "available_names": ["Type 2 Diabetes"]}