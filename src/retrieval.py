"""Okapi BM25 over an in-memory inverted index."""

import heapq
import math

from .indexer import (
    Index,
    check_fresh,
    hashes,
    parse_index,
    read_index_bytes,
)
from .models import MinimalSource
from .tokenization import tokenize

K1 = 1.2
B = 0.75


class BM25:
    """Rank chunks; only chunks sharing a term with the query are scored."""

    def __init__(self, index: Index) -> None:
        """Invert the per-file term counts, in a deterministic order."""
        self.raw_directory = index.raw_directory
        self.sources: list[tuple[str, int, int]] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.lengths: list[int] = []
        for path in sorted(index.files):
            for chunk in index.files[path].chunks:
                number = len(self.sources)
                self.sources.append((path, chunk.start, chunk.end))
                self.lengths.append(sum(chunk.terms.values()))
                for term, count in chunk.terms.items():
                    self.postings.setdefault(term, []).append((number, count))
        self.average = sum(self.lengths) / max(len(self.lengths), 1) or 1.0

    def rank(self, query: str, k: int) -> list[int]:
        """Return the ids of the best ``k`` chunks, ties by path and start."""
        scores: dict[int, float] = {}
        total = len(self.sources)
        for term in sorted(set(tokenize(query))):
            postings = self.postings.get(term, [])
            found = len(postings)
            idf = math.log(1 + (total - found + 0.5) / (found + 0.5))
            for number, count in postings:
                norm = 1 - B + B * self.lengths[number] / self.average
                scores[number] = scores.get(number, 0.0) + idf * (
                    count * (K1 + 1) / (count + K1 * norm)
                )
        return heapq.nsmallest(k, scores, key=lambda n: (-scores[n], n))

    def source(self, number: int) -> MinimalSource:
        """Return the exported record of a chunk id."""
        path, start, end = self.sources[number]
        return MinimalSource(
            file_path=path,
            first_character_index=start,
            last_character_index=end,
        )

    def search(self, query: str, k: int) -> list[MinimalSource]:
        """Return the best ``k`` sources."""
        return [self.source(number) for number in self.rank(query, k)]


def load_index(processed_directory: str) -> tuple[Index, bytes]:
    """Load the index once, checking it matches the corpus on disk."""
    data = read_index_bytes(processed_directory)
    index = parse_index(data)
    check_fresh(index.raw_directory, hashes(index))
    return index, data
