"""Rebuild only the files whose content changed."""

from .indexer import Index, build_index, parse_index, read_index_bytes
from .paths import RagError


def load_previous(processed_directory: str) -> Index | None:
    """Return the existing index, or ``None`` if unusable."""
    try:
        return parse_index(read_index_bytes(processed_directory))
    except RagError:
        return None


def update_index(
    raw_directory: str, processed_directory: str, max_chunk_size: int
) -> tuple[Index, dict[str, int]]:
    """Reuse unchanged files; the result equals a clean rebuild."""
    return build_index(
        raw_directory,
        processed_directory,
        max_chunk_size,
        load_previous(processed_directory),
    )
