# Member 2 – ChromaDB Vector Tool

## What this component does

It indexes educational diabetes documents in a persistent ChromaDB collection and retrieves semantically relevant passages with their source metadata.

## Folder contents

- `source_docs/`: 10 curated Markdown knowledge documents (each with title/organization/topic/source_url front matter).
- `sources.md`: source register and safety notes.
- `build_vectordb.py`: reads, chunks (whole paragraphs/sentences, never mid-word), embeds, and stores documents. Re-running it syncs the DB with `source_docs/` and removes stale chunks.
- `vector_tool.py`: callable search function for the agent/tool layer.
- `standalone_run.py`: builds the database and runs relevance, topic-filter, off-topic and error-handling checks; writes `standalone_run.log` with real PASS/FAIL results.
- `requirements.txt`: Python dependencies.

## Setup

Use Python 3.10+ in a virtual environment.

```bash
python -m venv .venv

# Windows:
.venv\Scripts\activate

# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

The first build downloads the `all-MiniLM-L6-v2` embedding model if it is not already cached. Internet access is needed for that first download.

## Build the vector database

```bash
python build_vectordb.py
```

To delete and rebuild the collection:

```bash
python build_vectordb.py --reset
```

The database is persisted in `chroma_db/`. Do not delete this folder if you want to reuse the built index.

## Run standalone tests

```bash
python standalone_run.py
```

This creates `standalone_run.log` (build summary, retrieved passages/sources, and a PASS/FAIL line per check). **Submit both `chroma_db/` and `standalone_run.log` after running it on your machine.**

After the first successful run, pin the versions you tested:

```bash
pip freeze | grep -iE "chromadb|sentence-transformers|torch"
```

Copy the relevant package versions into `requirements.txt`.

## Use from another Python file

```python
from vector_tool import search_diabetes_knowledge

result = search_diabetes_knowledge(
    query="What are the risk factors for type 2 diabetes?",
    top_k=3,
    topic="risk_factors",  # optional
)

if result["success"]:
    for item in result["data"]["results"]:
        print(item["text"])
        print(item["source"])
else:
    print(result["error"])
```

## Function contract for Member 5 / team integration

```python
search_diabetes_knowledge(
    query: str,
    top_k: int = 5,
    topic: str | None = None,
    max_distance: float | None = 0.75
) -> dict
```

Returns a JSON-serializable object:

- Success: `{"success": true, "data": {"query": ..., "count": ..., "results": [...]}, "error": null}`
- Failure: `{"success": false, "data": null, "error": {"code": ..., "message": ...}}`

Each result contains `id`, `text`, `source` (URL), `title`, `organization`, `topic`, `file_name`, `chunk_index`, `distance`.

Lower distance = closer match (cosine distance). It is not a calibrated confidence score.

**Relevance threshold:** passages with `distance > max_distance` are dropped. If nothing is close enough, the call still succeeds with `count: 0` and `data["note"]`, so the agent knows not to answer from this knowledge base. Tune `DEFAULT_MAX_DISTANCE` in `vector_tool.py` using the off-topic check in `standalone_run.py`.

**Error codes:** `INVALID_QUERY`, `INVALID_TOP_K`, `INVALID_TOPIC` (message lists the valid topics), `INVALID_MAX_DISTANCE`, `DB_NOT_FOUND`, `EMPTY_DATABASE`, `VECTOR_SEARCH_ERROR`.

**Speed:** the collection and embedding model are opened once and cached, so only the first call is slow. If you rebuild the DB inside a running process, call `vector_tool.clear_cache()`.

## Topic filters

`diabetes_basics`, `diabetes_types`, `symptoms`, `risk_factors`, `prevention`, `screening`, `diagnostic_tests`, `prediabetes`, `complications`.

Unknown topics return `INVALID_TOPIC`.

## Important integration note

The assignment sheet says all members should agree on the three tool function signatures and the shared success/error JSON format on Day 1. Confirm this function name and schema (including the new optional `max_distance` argument and `data["note"]` field) with Member 5. If the team agreed on something different, change the wrapper to match it.

## Medical safety

This retrieval component supplies educational source passages only. It does not assess an individual's medical risk, diagnose diabetes, or replace professional medical advice.
