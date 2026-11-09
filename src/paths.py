"""Default locations and safe file access."""

import os
import tempfile
from pathlib import Path

RAW_DIRECTORY = "data/raw"
PROCESSED_DIRECTORY = "data/processed"
OUTPUT_DIRECTORY = "data/output"
SEARCH_DIRECTORY = f"{OUTPUT_DIRECTORY}/search_results"
ANSWER_DIRECTORY = f"{OUTPUT_DIRECTORY}/search_results_and_answer"
INDEX_FILE = "index.json"


class RagError(Exception):
    """An expected failure, reported to the user without a traceback."""


def project_path(path: Path) -> str:
    """Return ``path`` relative to the current directory, POSIX style.

    Symlinks are not resolved, so a symlinked ``data`` folder keeps the
    ``data/raw/...`` prefix used for exact path matching.
    """
    return Path(os.path.relpath(path)).as_posix()


def read_text(path: Path) -> str:
    """Read UTF-8 text keeping every character, including ``\\r\\n``."""
    with open(path, encoding="utf-8", newline="") as handle:
        return handle.read()


def read_source(file_path: str, raw_directory: str) -> str:
    """Read a file named by input JSON, refusing paths outside the corpus."""
    path = Path(file_path)
    if not path.resolve().is_relative_to(Path(raw_directory).resolve()):
        raise RagError(f"source outside {raw_directory}: {file_path}")
    try:
        return read_text(path)
    except (OSError, UnicodeDecodeError) as error:
        raise RagError(f"cannot read source {file_path}: {error}") from error


def write_atomic(path: Path, content: bytes) -> None:
    """Write through a temporary file so readers never see a partial one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
