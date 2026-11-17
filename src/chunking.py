"""Split source files into character spans of bounded size.

Every strategy produces *cut points*: offsets where a chunk may start, each
with a level (lower is a better place to cut). ``split`` then walks the file
once, always choosing the best cut that fits in the size limit.
"""

import ast
import bisect
import re
import warnings
from dataclasses import dataclass

MAX_CHUNK_SIZE = 2000

# Same line terminators as the Python tokenizer (str.splitlines knows more).
_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+\Z")
_HEADING = re.compile(r" {0,3}(#{1,6})[ \t]+(.+)")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")

_DEFINITION = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


@dataclass(frozen=True)
class Section:
    """A named region (class, function or heading) used for ranking."""

    start: int
    end: int
    name: str


@dataclass(frozen=True)
class Chunk:
    """A half-open span of the original text and its enclosing names."""

    start: int
    end: int
    titles: tuple[str, ...]


def _line_starts(text: str) -> list[int]:
    """Return the offset of the first character of every line."""
    return [match.start() for match in _LINE.finditer(text)]


def _add(cuts: dict[int, int], offset: int, level: int) -> None:
    """Record a cut point, keeping the best (lowest) level."""
    cuts[offset] = min(level, cuts.get(offset, level))


def _plain_cuts(text: str, lines: list[int]) -> dict[int, int]:
    """Cut points for any text: after blank lines, then at any line."""
    cuts: dict[int, int] = {}
    blank = False
    for start, end in zip(lines, lines[1:] + [len(text)]):
        _add(cuts, start, 2 if blank else 3)
        blank = not text[start:end].strip()
    return cuts


def _python_structure(
    text: str, lines: list[int]
) -> tuple[dict[int, int], list[Section]]:
    """Cut points and sections from the syntax tree, if the file parses."""
    cuts = _plain_cuts(text, lines)
    sections: list[Section] = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return cuts, sections

    def visit(nodes: list[ast.stmt], depth: int) -> None:
        """Walk definitions; only line numbers are used, never columns."""
        for node in nodes:
            if not isinstance(node, _DEFINITION):
                continue
            first = min(
                [node.lineno] + [d.lineno for d in node.decorator_list]
            )
            start = lines[first - 1]
            last = node.end_lineno or node.lineno
            end = lines[last] if last < len(lines) else len(text)
            _add(cuts, start, min(depth, 1))
            if end < len(text):
                _add(cuts, end, min(depth, 1))
            sections.append(Section(start, end, node.name))
            visit(node.body, depth + 1)

    visit(tree.body, 0)
    return cuts, sections


def _markdown_structure(
    text: str, lines: list[int]
) -> tuple[dict[int, int], list[Section]]:
    """Cut at headings (level 0) and around fenced blocks (level 1)."""
    cuts = _plain_cuts(text, lines)
    headings: list[tuple[int, int, str]] = []
    fence = ""
    for start, end in zip(lines, lines[1:] + [len(text)]):
        line = text[start:end]
        opened = _FENCE.match(line)
        if fence:
            cuts[start] = 3  # blank lines inside a block are not paragraphs
            closes = opened and opened.group(1).startswith(fence)
            if closes and not line.strip().strip(fence[0]):
                fence = ""
                if end < len(text):
                    _add(cuts, end, 1)
            continue
        if opened:
            fence = opened.group(1)
            _add(cuts, start, 1)
            continue
        heading = _HEADING.match(line)
        if heading:
            _add(cuts, start, 0)
            headings.append(
                (start, len(heading.group(1)), heading.group(2).strip())
            )
    sections = []
    for index, (start, depth, name) in enumerate(headings):
        end = next(
            (s for s, d, _ in headings[index + 1:] if d <= depth), len(text)
        )
        sections.append(Section(start, end, name))
    return cuts, sections


def split(
    text: str,
    cuts: dict[int, int],
    max_size: int,
    breaks: list[int] | None = None,
) -> list[tuple[int, int]]:
    """Partition ``text`` into spans of at most ``max_size`` characters.

    A span never crosses one of the sorted ``breaks``. Otherwise, among cuts
    between a quarter of the limit and the limit, take the best level and,
    at that level, the farthest. With no cut available (one giant line) cut
    exactly at the limit, which always makes progress.
    """
    offsets = sorted(cuts)
    breaks = breaks or []
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        following = bisect.bisect_right(breaks, start)
        stop = breaks[following] if following < len(breaks) else len(text)
        end = stop
        if stop - start > max_size:
            low = bisect.bisect_right(offsets, start + max_size // 4)
            high = bisect.bisect_right(offsets, start + max_size)
            if low == high:
                low = bisect.bisect_right(offsets, start)
            end = start + max_size
            if low < high:
                end = min(offsets[low:high], key=lambda o: (cuts[o], -o))
        spans.append((start, end))
        start = end
    return spans


def chunk_text(text: str, suffix: str, max_size: int) -> list[Chunk]:
    """Chunk a file with the strategy matching its suffix."""
    if not 1 <= max_size <= MAX_CHUNK_SIZE:
        raise ValueError(f"chunk size must be in 1..{MAX_CHUNK_SIZE}")
    lines = _line_starts(text)
    breaks: list[int] = []
    if suffix == ".py":
        cuts, sections = _python_structure(text, lines)
    elif suffix in (".md", ".mdx"):
        cuts, sections = _markdown_structure(text, lines)
        # A new heading is a new topic: never pack across it.
        breaks = [section.start for section in sections]
    else:
        cuts, sections = _plain_cuts(text, lines), []
    # Aim below the ceiling: a short reference span inside a long chunk falls
    # under the 0.05 IoU needed to count as found (2000 gives 1500).
    target = max(1, max_size * 3 // 4)
    return [
        Chunk(
            start,
            end,
            tuple(s.name for s in sections if s.start < end and start < s.end),
        )
        for start, end in split(text, cuts, target, breaks)
        if not text[start:end].isspace()
    ]
