# Neo4j Graph Schema — Diabetes Knowledge Graph

![schema](schema.png)

## Node types (labels)

| Label | Meaning | Properties | Count |
|---|---|---|---|
| Condition | A type of diabetes | name, description | 4 |
| Symptom | A sign the person may notice | name, description | 9 |
| RiskFactor | Something that increases the risk | name, description | 10 |
| Test | A screening / diagnosis blood test | name, description (includes the normal and diabetes ranges) | 5 |

Every `name` is unique in the whole graph.

## Relationship types

| Relationship | From → To | Example |
|---|---|---|
| HAS_SYMPTOM | Condition → Symptom | Type 2 Diabetes → Excessive Thirst |
| HAS_RISK_FACTOR | Condition → RiskFactor | Type 2 Diabetes → Overweight or Obesity |
| DIAGNOSED_BY | Condition → Test | Prediabetes → HbA1c Test |
| CAN_LEAD_TO | Condition → Condition | Prediabetes → Type 2 Diabetes |

Total: 28 nodes, 53 relationships.

## Data files

- `data/nodes.csv` — columns: `type, name, description`
- `data/relationships.csv` — columns: `from, relation, to`

## Tool function

```python
query_graph(entity_name: str) -> dict
```

Success:
```json
{"status": "success", "entity": "Prediabetes", "type": "Condition",
 "description": "...", "relationships": [{"from": "Prediabetes", "relation": "CAN_LEAD_TO",
 "to": "Type 2 Diabetes", "other_type": "Condition", "other_description": "..."}],
 "source": "Neo4j diabetes knowledge graph"}
```

Error:
```json
{"status": "error", "message": "'Cancer' was not found in the graph.", "available_names": ["..."]}
```

Note: this graph is for education only, not for medical diagnosis.
