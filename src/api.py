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


def make_server(processed_directory: str, port: int) -> HTTPServer:
    """Build a sequential server on the loopback address."""
    service = Service(processed_directory)

    class Handler(BaseHTTPRequestHandler):
        """Translate HTTP requests into service calls."""

        timeout = 30

        def _reply(self, status: int, payload: dict[str, Any]) -> None:
            """Send a JSON response."""
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _local(self) -> bool:
            """Reject other host names (DNS rebinding protection)."""
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            return host in (HOST, "localhost")

        def do_GET(self) -> None:
            """Report health."""
            if self._local() and self.path == "/health":
                self._reply(200, {"status": "ok"})
            else:
                self._reply(404, {"error": "not found"})

        def do_POST(self) -> None:
            """Handle search and answer requests."""
            if not self._local() or self.path not in ("/search", "/answer"):
                self._reply(404, {"error": "not found"})
                return
            # Requiring JSON stops web pages from posting without CORS.
            if self.headers.get_content_type() != "application/json":
                self._reply(415, {"error": "use application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("bad body size")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
                self._reply(200, service.handle(self.path, body))
            except (ValueError, RecursionError, RagError) as error:
                self._reply(400, {"error": str(error)})
            except Exception as error:  # Keep serving after a failure.
                self.log_error("internal error: %r", error)
                self._reply(500, {"error": "internal error"})

    return HTTPServer((HOST, port), Handler)
