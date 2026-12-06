from langchain_core.messages import AIMessage
from tool_node import tool_node

FULL = {"pregnancies": 2, "glucose": 148, "blood_pressure": 72, "skin_thickness": 35,
        "insulin": 0, "bmi": 33.6, "diabetes_pedigree_function": 0.627, "age": 50}

# fake LLM message with 6 tool calls: 3 ok, then bad value, missing args, unknown tool
msg = AIMessage(content="", tool_calls=[
    {"name": "query_graph", "id": "c1", "args": {"entity_name": "Prediabetes"}},
    {"name": "predict_diabetes_risk", "id": "c2", "args": FULL},
    {"name": "search_documents", "id": "c3",
     "args": {"query": "how to prevent type 2 diabetes"}},
    {"name": "predict_diabetes_risk", "id": "c4", "args": {**FULL, "glucose": 900}},
    {"name": "predict_diabetes_risk", "id": "c5", "args": {"glucose": 130}},
    {"name": "fake_tool", "id": "c6", "args": {}},
])
result = tool_node({"messages": [msg], "iteration": 1})
for m in result["messages"]:
    print(m.name, "->", m.content[:150])