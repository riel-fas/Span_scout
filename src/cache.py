"""Cache the inverted index and query results on disk.

Both caches are keyed by the SHA-256 of ``index.json``, so any change of
content or chunking configuration invalidates them after re-indexing.
"""

import hashlib
import json
import marshal
from pathlib import Path

from .indexer import check_fresh, hashes
from .paths import write_atomic
from .retrieval import BM25, load_index

COMPILED_FILE = "bm25.cache"
QUERY_FILE = "queries.cache.json"


def load_bm25(processed_directory: str, fingerprint: str) -> BM25:
    """Restore the compiled inverted index, or build and save it."""
    path = Path(processed_directory, COMPILED_FILE)
    try:
        state = marshal.loads(path.read_bytes())
        if state["fingerprint"] == fingerprint:
            check_fresh(state["raw_directory"], state["hashes"])
            retriever = BM25.__new__(BM25)
            retriever.__dict__.update(state["retriever"])
            return retriever
    except (OSError, EOFError, ValueError, TypeError, KeyError):
        pass  # Missing or damaged cache: rebuild it below.
    index, _ = load_index(processed_directory)
    retriever = BM25(index)
    state = {
        "fingerprint": fingerprint,
        "raw_directory": index.raw_directory,
        "hashes": hashes(index),
        "retriever": vars(retriever),
    }
    write_atomic(path, marshal.dumps(state))
    return retriever
