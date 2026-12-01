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
