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


class QueryCache:
    """Persisted map from (mode, k, query) to ranked chunk ids."""

    def __init__(
        self, processed_directory: str, fingerprint: str, ranking: str
    ) -> None:
        """Load entries made with the same index; drop the others.

        ``ranking`` describes the ranking parameters, so changing one of
        them never returns an old result.
        """
        self.ranking = ranking
        self.path = Path(processed_directory, QUERY_FILE)
        self.fingerprint = fingerprint
        self.entries: dict[str, list[int]] = {}
        self.hits = 0
        self.misses = 0
        try:
            stored = json.loads(self.path.read_bytes())
            if stored["fingerprint"] == fingerprint:
                self.entries = dict(stored["entries"])
        except (OSError, ValueError, TypeError, KeyError):
            pass

    def key(self, mode: str, k: int, query: str) -> str:
        """Hash everything that determines a result."""
        data = json.dumps([self.ranking, mode, k, query]).encode()
        return hashlib.sha256(data).hexdigest()

    def get(self, mode: str, k: int, query: str) -> list[int] | None:
        """Return a cached ranking, counting hits and misses."""
        ids = self.entries.get(self.key(mode, k, query))
        self.hits += ids is not None
        self.misses += ids is None
        return ids

    def put(self, mode: str, k: int, query: str, ids: list[int]) -> None:
        """Remember a ranking until ``save`` writes it."""
        self.entries[self.key(mode, k, query)] = ids

    def save(self) -> None:
        """Persist the cache."""
        data = {"fingerprint": self.fingerprint, "entries": self.entries}
        write_atomic(self.path, json.dumps(data).encode())
