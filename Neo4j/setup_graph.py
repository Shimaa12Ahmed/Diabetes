# setup_graph.py
# Loads the diabetes knowledge graph into Neo4j.
# Run it once:  python setup_graph.py
# It is safe to run again because we use MERGE (no duplicates).

import csv
import json
import os

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()  # read NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD from the .env file

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

# Only these labels and relationship types are allowed.
# (Neo4j does not allow labels as $parameters, so we check them ourselves.)
ALLOWED_LABELS = ["Condition", "Symptom", "RiskFactor", "Test"]
ALLOWED_RELATIONS = ["HAS_SYMPTOM", "HAS_RISK_FACTOR", "DIAGNOSED_BY", "CAN_LEAD_TO"]


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def create_nodes(session, nodes):
    for node in nodes:
        label = node["type"]
        if label not in ALLOWED_LABELS:
            print("Skipped unknown node type:", label)
            continue
        query = f"MERGE (n:{label} {{name: $name}}) SET n.description = $description"
        session.run(query, name=node["name"], description=node["description"])
    print("Nodes created:", len(nodes))


def create_relationships(session, relationships):
    for rel in relationships:
        relation = rel["relation"]
        if relation not in ALLOWED_RELATIONS:
            print("Skipped unknown relationship:", relation)
            continue
        query = (
            "MATCH (a {name: $from_name}) "
            "MATCH (b {name: $to_name}) "
            f"MERGE (a)-[:{relation}]->(b)"
        )
        session.run(query, from_name=rel["from"], to_name=rel["to"])
    print("Relationships created:", len(relationships))


def save_vocabulary(nodes):
    # A list of all names, grouped by type, so the team (and the LLM prompt)
    # know which entity names exist in the graph.
    vocabulary = {}
    for node in nodes:
        vocabulary.setdefault(node["type"], []).append(node["name"])
    with open("graph_vocabulary.json", "w", encoding="utf-8") as f:
        json.dump(vocabulary, f, indent=2)
    print("Saved graph_vocabulary.json")


def main():
    nodes = read_csv("data/nodes.csv")
    relationships = read_csv("data/relationships.csv")

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as session:
        create_nodes(session, nodes)
        create_relationships(session, relationships)

        # quick check: count what is in the database now
        node_count = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        rel_count = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        print(f"Database now has {node_count} nodes and {rel_count} relationships")
    driver.close()

    save_vocabulary(nodes)


if __name__ == "__main__":
    main()
