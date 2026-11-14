"""One tokenizer for both indexing and querying."""

import re

_WORD = re.compile(r"\w+(?:\.\w+)*")
_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
# Common English words of questions and prose; they carry no topic.
STOP_WORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it of on or "
    "that the this to what when where which who why will with you your".split()
)


def stem(word: str) -> str:
    """Strip plural, ``-ing``, ``-ed`` and a final ``e`` from plain words.

    Deliberately crude: it only has to map both sides of a match the same
    way ("enabling", "enabled" and "enable" all become ``enabl``).
    Identifiers with digits or underscores are left alone.
    """
    if not word.isalpha():
        return word
    if len(word) > 3 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif (
        len(word) > 3
        and word.endswith("s")
        and not word.endswith(("ss", "us", "is"))
    ):
        word = word[:-1]
    for suffix in ("ing", "ed"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            word = word[: -len(suffix)]
            if len(word) > 3 and word[-1] == word[-2] not in "lsz":
                word = word[:-1]
            break
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]
    return word


def _words(text: str) -> list[str]:
    """Lower-cased tokens keeping identifiers and also their parts.

    ``vllm.LLMEngine.add_request`` yields the dotted name, ``llmengine``,
    ``llm``, ``engine``, ``add_request``, ``add`` and ``request``.
    """
    tokens: list[str] = []
    for match in _WORD.finditer(text):
        word = match.group()
        names = word.split(".")
        if len(names) > 1:
            tokens.append(word.lower())
        for name in names:
            tokens.append(name.lower())
            parts = [
                part
                for piece in name.split("_")
                for part in (_PART.findall(piece) or [piece])
                if part
            ]
            if len(parts) > 1:
                tokens.extend(part.lower() for part in parts)
    return tokens


def tokenize(text: str) -> list[str]:
    """Return the searchable terms of a chunk or of a query."""
    return [stem(word) for word in _words(text) if word not in STOP_WORDS]
