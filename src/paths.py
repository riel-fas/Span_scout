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
