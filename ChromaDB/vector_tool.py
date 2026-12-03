"""Search the diabetes education ChromaDB and return source-grounded passages."""

from functools import lru_cache

import chromadb

from build_vectordb import (
    COLLECTION_NAME, DB_DIR, get_embedding_function,
)

# Cosine distance: 0 = identical meaning, ~1 = unrelated. Passages farther than
# this are treated as "not relevant". Tune it using standalone_run.py's
# off-topic check (relevant queries land around 0.3-0.5, unrelated ones ~0.9+).
DEFAULT_MAX_DISTANCE = 0.75


@lru_cache(maxsize=1)
def _load():
    """Open the collection ONCE and reuse it (opening + loading the model is slow).
    Returns (collection, sorted list of topics that exist in the DB)."""
    if not DB_DIR.exists():
        raise FileNotFoundError("ChromaDB was not found. Run: python build_vectordb.py")
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
    )
    metadatas = collection.get(include=["metadatas"])["metadatas"] or []
    topics = sorted({m["topic"] for m in metadatas if m.get("topic")})
    return collection, topics


def clear_cache() -> None:
    """Forget the cached connection (call after rebuilding the DB in the same process)."""
    _load.cache_clear()


def _error(code: str, message: str) -> dict:
    return {"success": False, "data": None,
            "error": {"code": code, "message": message}}


def search_diabetes_knowledge(
    query: str,
    top_k: int = 5,
    topic: str | None = None,
    max_distance: float | None = DEFAULT_MAX_DISTANCE,
) -> dict:
    """
    Find relevant diabetes education passages.

    Args:
        query: Natural-language question from the user/agent.
        top_k: Maximum number of passages to return (1-10).
        topic: Optional filter. Must be one of the topics in the DB, e.g.
               'risk_factors', 'symptoms', 'prevention', 'diagnostic_tests'.
        max_distance: Drop passages farther than this cosine distance. None = keep all.

    Returns a JSON-serializable dict: {"success", "data", "error"}.
    If nothing is relevant enough, success is True with count 0 and a "note".
    """
    if not isinstance(query, str) or not query.strip():
        return _error("INVALID_QUERY", "query must be a non-empty string")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 10:
        return _error("INVALID_TOP_K", "top_k must be an integer between 1 and 10")
    if max_distance is not None and (
        isinstance(max_distance, bool)
        or not isinstance(max_distance, (int, float))
        or max_distance <= 0
    ):
        return _error("INVALID_MAX_DISTANCE",
                      "max_distance must be a positive number or None")
    if topic is not None and (not isinstance(topic, str) or not topic.strip()):
        return _error("INVALID_TOPIC", "topic must be a non-empty string or None")

    try:
        collection, topics = _load()
        if topic is not None:
            topic = topic.strip().lower()
            if topic not in topics:
                return _error("INVALID_TOPIC",
                              f"Unknown topic '{topic}'. Valid topics: {topics}")

        total = collection.count()
        if total == 0:
            return _error("EMPTY_DATABASE",
                          "The ChromaDB collection is empty. Run build_vectordb.py.")

        kwargs = {
            "query_texts": [query.strip()],
            "n_results": min(top_k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if topic:
            kwargs["where"] = {"topic": topic}
        response = collection.query(**kwargs)

        results = []
        for doc_id, passage, metadata, distance in zip(
            response["ids"][0], response["documents"][0],
            response["metadatas"][0], response["distances"][0],
        ):
            if max_distance is not None and distance > max_distance:
                continue
            results.append({
                "id": doc_id,
                "text": passage,
                "source": metadata.get("source_url", ""),
                "title": metadata.get("title", ""),
                "organization": metadata.get("organization", ""),
                "topic": metadata.get("topic", ""),
                "file_name": metadata.get("file_name", ""),
                "chunk_index": metadata.get("chunk_index"),
                "distance": float(distance),
            })

        data = {"query": query, "count": len(results), "results": results}
        if not results:
            data["note"] = ("No passages were close enough to the question. "
                            "Do not answer from this knowledge base.")
        return {"success": True, "data": data, "error": None}

    except FileNotFoundError as exc:
        return _error("DB_NOT_FOUND", str(exc))
    except Exception as exc:
        clear_cache()  # the cached connection may be stale; reconnect next call
        return _error("VECTOR_SEARCH_ERROR", str(exc))


if __name__ == "__main__":
    import json
    sample = search_diabetes_knowledge(
        "What are common risk factors for type 2 diabetes?", top_k=3
    )
    print(json.dumps(sample, indent=2, ensure_ascii=False))
