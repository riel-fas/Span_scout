"""A small HTTP API bound to the loopback interface."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from .generation import Generator, read_snippets
from .hybrid import Searcher
from .paths import INDEX_FILE, RagError

HOST = "127.0.0.1"
MAX_BODY = 100_000
MAX_K = 100


class Service:
    """Keep the index and the model loaded between requests."""

    def __init__(self, processed_directory: str) -> None:
        """Remember where the index is; load on first use."""
        self.processed_directory = processed_directory
        self.generator: Generator | None = None
        self.searchers: dict[str, tuple[int, Searcher]] = {}

    def searcher(self, mode: str) -> Searcher:
        """Return a searcher, reloading it when the index file changes."""
        try:
            path = Path(self.processed_directory, INDEX_FILE)
            stamp = path.stat().st_mtime_ns
        except OSError as error:
            raise RagError("no index: run the index command") from error
        if self.searchers.get(mode, (None, None))[0] != stamp:
            self.searchers[mode] = (
                stamp, Searcher(self.processed_directory, mode)
            )
        return self.searchers[mode][1]

    def handle(self, route: str, body: dict[str, Any]) -> dict[str, Any]:
        """Serve ``/search`` and ``/answer``."""
        query = body.get("query")
        k = body.get("k", 5)
        mode = body.get("mode", "bm25")
        if query is None:
            raise RagError("missing field 'query'")
        if not isinstance(query, str) or not isinstance(mode, str):
            raise RagError("'query' and 'mode' must be strings")
        if type(k) is not int or not 0 <= k <= MAX_K:
            raise RagError(f"'k' must be an integer in 0..{MAX_K}")
        searcher = self.searcher(mode)
        sources = searcher.search(query, k)
        reply: dict[str, Any] = {
            "question": query,
            "retrieved_sources": [source.model_dump() for source in sources],
        }
        if route == "/answer":
            raw = searcher.bm25.raw_directory
            self.generator = self.generator or Generator()
            reply["answer"] = self.generator.answer(
                query, read_snippets(sources, raw)
            )
        return reply
