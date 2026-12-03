"""Reciprocal rank fusion, and the retriever used by all commands."""

import hashlib
from collections.abc import Callable

from .cache import QueryCache, load_bm25
from .indexer import read_index_bytes
from .models import MinimalSource
from .paths import RagError
from .retrieval import B, BM25, K1, load_index
from .semantic import EMBEDDING_MODEL, SemanticIndex

MODES = ("bm25", "semantic", "hybrid")
RRF_CONSTANT = 60
FUSION_DEPTH = 50


def reciprocal_rank_fusion(rankings: list[list[int]], k: int) -> list[int]:
    """Score each id by the sum of ``1 / (60 + rank)`` over the rankings."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, number in enumerate(ranking, start=1):
            scores[number] = scores.get(number, 0.0) + 1 / (
                RRF_CONSTANT + position
            )
    return sorted(scores, key=lambda n: (-scores[n], n))[:k]


class Searcher:
    """Load the requested indexes once and answer many queries."""

    def __init__(
        self,
        processed_directory: str,
        mode: str = "bm25",
        cache: bool = False,
    ) -> None:
        """Load BM25 and, if asked, the vectors and the query cache."""
        if mode not in MODES:
            raise RagError(f"mode must be one of {', '.join(MODES)}")
        data = read_index_bytes(processed_directory)
        fingerprint = hashlib.sha256(data).hexdigest()
        self.mode = mode
        self.cache = None
        if cache:
            ranking = (
                f"{K1} {B} {RRF_CONSTANT} {FUSION_DEPTH} {EMBEDDING_MODEL}"
            )
            self.cache = QueryCache(processed_directory, fingerprint, ranking)
            self.bm25 = load_bm25(processed_directory, fingerprint)
        else:
            self.bm25 = BM25(load_index(processed_directory)[0])
        self.semantic = None
        if mode != "bm25":
            self.semantic = SemanticIndex(processed_directory, fingerprint)
        self.ranker: Callable[[str, int], list[int]] = self.bm25.rank
        if self.semantic:
            self.ranker = self.semantic.rank
        if mode == "hybrid":
            self.ranker = self._fuse

    def _fuse(self, query: str, k: int) -> list[int]:
        """Fuse the lexical and dense candidate lists."""
        assert self.semantic is not None
        depth = max(k, FUSION_DEPTH)
        return reciprocal_rank_fusion(
            [self.bm25.rank(query, depth), self.semantic.rank(query, depth)],
            k,
        )

    def search(self, query: str, k: int) -> list[MinimalSource]:
        """Return the best ``k`` sources."""
        ids = self.cache.get(self.mode, k, query) if self.cache else None
        if ids is None:
            ids = self.ranker(query, k)
            if self.cache:
                self.cache.put(self.mode, k, query, ids)
        try:
            return [self.bm25.source(number) for number in ids]
        except (IndexError, TypeError) as error:
            raise RagError("damaged query cache: delete it") from error

    def close(self) -> None:
        """Persist the query cache, if any."""
        if self.cache:
            self.cache.save()
