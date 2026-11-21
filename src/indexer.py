"""Walk the corpus, chunk it, and persist per-file term counts.

The stored index is grouped by file, which is what makes incremental
indexing cheap. The inverted index is derived from it at load time.
"""

import hashlib
import json
import os
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel, ValidationError
from tqdm import tqdm

from .chunking import MAX_CHUNK_SIZE, chunk_text
from .paths import INDEX_FILE, RagError, project_path, write_atomic
from .tokenization import tokenize

# Bump whenever chunking, tokenization or the file format changes.
INDEX_VERSION = 2
SUFFIXES = {".py", ".md", ".mdx", ".rst", ".txt"}
SKIP_DIRECTORIES = {
    ".git", "__pycache__", "node_modules", ".venv", "venv",
    ".mypy_cache", ".pytest_cache", "build", "dist",
}
MAX_FILE_BYTES = 2_000_000


class ChunkRecord(BaseModel):
    """A chunk span and the term frequencies used to rank it."""

    start: int
    end: int
    terms: dict[str, int]


class FileRecord(BaseModel):
    """Content hash and chunks of one corpus file."""

    sha256: str
    chunks: list[ChunkRecord]


class Index(BaseModel):
    """The persisted index."""

    version: int
    max_chunk_size: int
    raw_directory: str
    files: dict[str, FileRecord]


def walk_corpus(raw_directory: str) -> Iterator[tuple[Path, str]]:
    """Yield ``(path, skip_reason)`` for corpus files in a stable order."""
    for root, directories, names in os.walk(raw_directory):
        directories[:] = sorted(set(directories) - SKIP_DIRECTORIES)
        for name in sorted(names):
            path = Path(root, name)
            if path.is_symlink():
                yield path, "symbolic link"
            elif path.suffix.lower() not in SUFFIXES:
                yield path, "unsupported type"
            elif path.stat().st_size > MAX_FILE_BYTES:
                yield path, "larger than 2 MB"
            else:
                yield path, ""


def _decode(data: bytes) -> str | None:
    """Return the text of a file, or ``None`` if it looks binary."""
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def scan(
    raw_directory: str, verbose: bool = False
) -> tuple[dict[str, bytes], Counter[str]]:
    """Read every indexable file and count skipped ones by reason.

    Unsupported types are only counted; other skips are also named.
    """
    if not Path(raw_directory).is_dir():
        raise RagError(f"corpus directory not found: {raw_directory}")
    contents: dict[str, bytes] = {}
    skipped: Counter[str] = Counter()
    for path, reason in walk_corpus(raw_directory):
        if reason:
            skipped[reason] += 1
            if verbose and reason != "unsupported type":
                tqdm.write(f"skipped {path}: {reason}", file=sys.stderr)
            continue
        try:
            contents[project_path(path)] = path.read_bytes()
        except OSError:
            skipped["unreadable"] += 1
    return contents, skipped


def chunk_file(path: str, text: str, max_size: int) -> list[ChunkRecord]:
    """Chunk one file and count the terms of each chunk.

    Path and symbol/heading names are counted with the body; they influence
    ranking but are never part of the exported span.
    """
    records = []
    path_terms = tokenize(path.removeprefix("data/raw/"))
    for chunk in chunk_text(text, Path(path).suffix.lower(), max_size):
        terms = Counter(tokenize(text[chunk.start:chunk.end]))
        terms.update(path_terms)
        terms.update(tokenize(" ".join(chunk.titles)))
        records.append(
            ChunkRecord(start=chunk.start, end=chunk.end, terms=dict(terms))
        )
    return records


def build_index(
    raw_directory: str,
    processed_directory: str,
    max_chunk_size: int = MAX_CHUNK_SIZE,
    previous: Index | None = None,
) -> tuple[Index, dict[str, int]]:
    """Build and save the index, reusing unchanged files of ``previous``."""
    raw_directory = project_path(Path(raw_directory))
    contents, skipped = scan(raw_directory, verbose=True)
    if previous and (
        previous.version != INDEX_VERSION
        or previous.max_chunk_size != max_chunk_size
    ):
        previous = None
    old = previous.files if previous else {}
    files: dict[str, FileRecord] = {}
    report = Counter(added=0, changed=0, unchanged=0)
    for path, data in tqdm(contents.items(), desc="Indexing", unit="file"):
        digest = hashlib.sha256(data).hexdigest()
        record = old.get(path)
        if record and record.sha256 == digest:
            report["unchanged"] += 1
        else:
            text = _decode(data)
            if text is None:
                skipped["binary or not UTF-8"] += 1
                tqdm.write(
                    f"skipped {path}: binary or not UTF-8", file=sys.stderr
                )
                chunks = []
            else:
                chunks = chunk_file(path, text, max_chunk_size)
            report["changed" if record else "added"] += 1
            record = FileRecord(sha256=digest, chunks=chunks)
        files[path] = record
    if not any(record.chunks for record in files.values()):
        raise RagError(f"nothing to index under {raw_directory}")
    index = Index(
        version=INDEX_VERSION,
        max_chunk_size=max_chunk_size,
        raw_directory=raw_directory,
        files=files,
    )
    write_atomic(
        Path(processed_directory, INDEX_FILE),
        json.dumps(index.model_dump(), separators=(",", ":")).encode(),
    )
    report["removed"] = len(set(old) - set(files))
    report["chunks"] = sum(len(f.chunks) for f in files.values())
    report["files"] = len(files)
    for reason, count in sorted(skipped.items()):
        tqdm.write(f"skipped {count} file(s): {reason}", file=sys.stderr)
    return index, dict(report)
