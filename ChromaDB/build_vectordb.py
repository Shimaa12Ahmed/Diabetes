"""Build a persistent ChromaDB collection from the project's source_docs.

Run:  python build_vectordb.py            (build / sync)
      python build_vectordb.py --reset    (delete and rebuild from scratch)
"""

from functools import lru_cache
from pathlib import Path
import argparse
import json
import re

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

PROJECT_DIR = Path(__file__).resolve().parent
DOCS_DIR = PROJECT_DIR / "source_docs"
DB_DIR = PROJECT_DIR / "chroma_db"
COLLECTION_NAME = "diabetes_education"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # reads ~256 tokens (~1000 chars) max
CHUNK_SIZE = 1000      # max characters per chunk (approximate, see chunk_text)
CHUNK_OVERLAP = 200    # max characters repeated between neighbouring chunks
REQUIRED_META = ("title", "organization", "topic", "source_url")


@lru_cache(maxsize=1)
def get_embedding_function():
    """Create the embedding function once and reuse it (loading the model is slow)."""
    return SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)


def read_frontmatter(text: str) -> tuple[dict, str]:
    """Read the simple YAML-like metadata block used by our Markdown files."""
    metadata = {}
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            for line in parts[1].strip().splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    metadata[key.strip()] = value.strip().strip('"').strip("'")
            text = parts[2].strip()
    return metadata, text


def _split_long(text: str, size: int) -> list[str]:
    """Last-resort split of a very long sentence at word boundaries."""
    pieces, current = [], ""
    for word in text.split():
        if current and len(current) + 1 + len(word) > size:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        pieces.append(current)
    return pieces


def _split_units(text: str, chunk_size: int) -> list[str]:
    """Break text into whole paragraphs; split only paragraphs that are too long
    (first into sentences, then into words). Units are never cut mid-word."""
    units = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= chunk_size:
            units.append(para)
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", para):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) <= chunk_size:
                units.append(sentence)
            else:
                units.extend(_split_long(sentence, chunk_size))
    return units


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Pack whole paragraphs/sentences into chunks of at most ~chunk_size chars.

    Neighbouring chunks share up to `overlap` characters, but the overlap is made
    of WHOLE paragraphs/sentences, so a chunk never starts in the middle of a word.
    """
    text = text.strip()
    if not text:
        return []

    chunks, current, current_len = [], [], 0
    for unit in _split_units(text, chunk_size):
        extra = len(unit) + (2 if current else 0)   # 2 = the "\n\n" separator
        if current and current_len + extra > chunk_size:
            chunks.append("\n\n".join(current))
            # carry whole trailing units over as overlap
            carry, carry_len = [], 0
            for prev in reversed(current):
                add = len(prev) + (2 if carry else 0)
                if carry_len + add > overlap:
                    break
                carry.insert(0, prev)
                carry_len += add
            if carry and carry_len + 2 + len(unit) > chunk_size:
                carry, carry_len = [], 0            # overlap would make chunk too big
            current, current_len = carry, carry_len
            extra = len(unit) + (2 if current else 0)
        current.append(unit)
        current_len += extra
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def load_documents() -> tuple[list[str], list[str], list[dict]]:
    ids, texts, metadatas = [], [], []
    files = sorted(DOCS_DIR.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No Markdown source documents found in {DOCS_DIR}")

    for path in files:
        meta, content = read_frontmatter(path.read_text(encoding="utf-8"))
        missing = [k for k in REQUIRED_META if not meta.get(k)]
        if missing:
            raise ValueError(f"{path.name}: missing front-matter field(s): {missing}")

        # Remove the "# Title" line from the body and instead put the title at the
        # top of EVERY chunk, so later chunks still say what document they are from.
        content = re.sub(r"^#\s+.*\n+", "", content, count=1)
        for index, chunk in enumerate(chunk_text(content)):
            # Stable id (no content hash): editing a doc overwrites the same ids.
            ids.append(f"{path.stem}_{index}")
            texts.append(f"# {meta['title']}\n\n{chunk}")
            metadatas.append({
                "title": meta["title"],
                "organization": meta["organization"],
                "topic": meta["topic"],
                "source_url": meta["source_url"],
                "file_name": path.name,
                "chunk_index": index,
            })
    return ids, texts, metadatas


def build_database(reset: bool = False) -> dict:
    """Create/sync the persistent collection and return a build summary."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(DB_DIR))

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass  # collection did not exist yet

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )

    ids, texts, metadatas = load_documents()
    collection.upsert(ids=ids, documents=texts, metadatas=metadatas)

    # Sync: remove chunks that no longer exist in source_docs (edited/shortened
    # or deleted documents), so the DB always mirrors the files exactly.
    stale = sorted(set(collection.get(include=[])["ids"]) - set(ids))
    if stale:
        collection.delete(ids=stale)

    per_file = {}
    for m in metadatas:
        per_file[m["file_name"]] = per_file.get(m["file_name"], 0) + 1

    return {
        "success": True,
        "collection": COLLECTION_NAME,
        "database_path": str(DB_DIR),
        "documents": len(per_file),
        "chunks_indexed": len(ids),
        "stale_chunks_removed": len(stale),
        "collection_count": collection.count(),
        "chunks_per_file": per_file,
        "embedding_model": EMBEDDING_MODEL,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the diabetes ChromaDB.")
    parser.add_argument("--reset", action="store_true",
                        help="Delete and rebuild the collection from scratch.")
    args = parser.parse_args()
    print(json.dumps(build_database(reset=args.reset), indent=2))
