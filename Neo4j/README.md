# How to run the Neo4j graph tool

## 1. Install Neo4j (choose one)

**Option A — Neo4j Desktop (on your laptop)**
1. Download Neo4j Desktop from neo4j.com/download and install it.
2. Create a new local database (any name), set a password, and press **Start**.
3. The address is `bolt://localhost:7687` and the user is `neo4j`.

**Option B — Neo4j AuraDB Free (in the cloud, no install)**
1. Make a free account on neo4j.com/cloud/aura and create a free instance.
2. Download the credentials file it gives you (URI, user, password). The URI looks like `neo4j+s://xxxx.databases.neo4j.io`.

## 2. Install the Python packages

```
pip install neo4j python-dotenv
```

## 3. Put your connection details in `.env`

```
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
```

## 4. Load the data (run once)

```
python setup_graph.py
```

Expected output:
```
Nodes created: 28
Relationships created: 53
Database now has 28 nodes and 53 relationships
Saved graph_vocabulary.json
```

It is safe to run it again: MERGE does not create duplicates.

## 5. Test the tool on its own and save the run log

```
python graph_tool.py > logs/graph_tool_run_log.txt
```

## 6. See the graph (optional, nice for the discussion)

Open Neo4j Browser and run:
```
MATCH (n)-[r]->(m) RETURN n, r, m
```

To delete everything and start again:
```
MATCH (n) DETACH DELETE n
```
