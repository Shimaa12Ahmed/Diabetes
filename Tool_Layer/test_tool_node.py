from langchain_core.messages import AIMessage
from tool_node import tool_node

# fake LLM message asking for 4 tool calls: ok, bad value, missing args, unknown tool
msg = AIMessage(content="", tool_calls=[
    {"name": "query_graph", "id": "c1", "args": {"entity_name": "Prediabetes"}},
    {"name": "predict_diabetes_risk", "id": "c2",
     "args": {"glucose": 900, "bmi": 31, "age": 45, "blood_pressure": 85}},
    {"name": "predict_diabetes_risk", "id": "c3", "args": {"glucose": 130}},
    {"name": "fake_tool", "id": "c4", "args": {}},
])
result = tool_node({"messages": [msg], "iteration": 1})
for m in result["messages"]:
    print(m.name, "->", m.content[:150])