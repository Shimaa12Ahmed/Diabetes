# graph_tool.py
# The Neo4j graph tool. The agent calls query_graph(entity_name).
# It finds the entity in the graph and returns all its relationships as JSON.

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

NEO4J_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = NEO4J_DIR.parent
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(NEO4J_DIR / ".env")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = (os.getenv("NEO4J_PASSWORD") or "").strip()

# 1) find the entity (not case sensitive)
FIND_ENTITY_QUERY = """
MATCH (n)
WHERE toLower(n.name) = toLower($name)
RETURN n.name AS name, labels(n)[0] AS type, n.description AS description
"""

# 2) get every relationship connected to it (both directions)
RELATIONSHIPS_QUERY = """
MATCH (n {name: $name})-[r]-(m)
RETURN startNode(r).name AS from, type(r) AS relation, endNode(r).name AS to,
       labels(m)[0] AS other_type, m.description AS other_description
"""

# 3) list all names (used when the entity is not found)
ALL_NAMES_QUERY = "MATCH (n) RETURN n.name AS name ORDER BY name"


def query_graph(entity_name):
    """
    Look up a diabetes-related entity in the Neo4j knowledge graph.

    entity_name: name of a condition, symptom, risk factor or test,
                 for example "Type 2 Diabetes" or "Excessive Thirst".
    Returns a dictionary with "status" = "success" or "error".
    """
    # check the input first
    if not isinstance(entity_name, str) or entity_name.strip() == "":
        return {"status": "error", "message": "entity_name must be a non-empty text."}

    entity_name = entity_name.strip()

    if not NEO4J_PASSWORD:
        return {
            "status": "error",
            "message": "NEO4J_PASSWORD is not configured in the environment or project .env file.",
        }

    driver = None
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        with driver.session() as session:
            entity = session.run(FIND_ENTITY_QUERY, name=entity_name).single()

            # entity not in the graph -> tell the agent which names exist
            if entity is None:
                names = [row["name"] for row in session.run(ALL_NAMES_QUERY)]
                return {
                    "status": "error",
                    "message": f"'{entity_name}' was not found in the graph.",
                    "available_names": names,
                }

            relationships = []
            for row in session.run(RELATIONSHIPS_QUERY, name=entity["name"]):
                relationships.append({
                    "from": row["from"],
                    "relation": row["relation"],
                    "to": row["to"],
                    "other_type": row["other_type"],
                    "other_description": row["other_description"],
                })
        return {
            "status": "success",
            "entity": entity["name"],
            "type": entity["type"],
            "description": entity["description"],
            "relationships": relationships,
            "source": "Neo4j diabetes knowledge graph",
        }

    except Exception as e:
        # Keep credentials and SDK request details out of tool results and logs.
        return {
            "status": "error",
            "message": (
                f"Graph database error ({type(e).__name__}). Verify Neo4j is running "
                "and NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD are correct."
            ),
        }
    finally:
        if driver is not None:
            driver.close()


# Run this file directly to test the tool on its own:
#   python graph_tool.py
if __name__ == "__main__":
    tests = [
        "Type 2 Diabetes",       # a condition
        "excessive thirst",      # a symptom, lower case on purpose
        "HbA1c Test",            # a test
        "Prediabetes",           # has a CAN_LEAD_TO relationship
        "Cancer",                # not in the graph -> error
        "",                      # empty input -> error
    ]
    for t in tests:
        print("=" * 60)
        print("INPUT:", repr(t))
        print(json.dumps(query_graph(t), indent=2))
