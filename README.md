# SpanScout

**Search a Python repository, jump to the matching code, and ask questions about what you found.**

SpanScout turns source files and documentation into a local search index. Every result includes a file path and the exact character range you can open to verify it. Search works without a language model. For a written answer, SpanScout passes the highest-ranked passages to Qwen on your CPU.


## Quick start

Try SpanScout on its own source code. Run these commands from the directory containing `pyproject.toml`. You need [uv](https://docs.astral.sh/uv/) and Python 3.10–3.12. The project selects Python 3.12 by default.

```bash
uv sync --locked
uv run python -m src index --raw_directory src
uv run python -m src search "How does reciprocal rank fusion combine rankings?" --k 3
```

The first result in this version is:

```text
src/hybrid.py [0:898]
```

Open that slice and you’ll find `reciprocal_rank_fusion()`. It gives each result a contribution of `1 / (60 + rank)` each time it appears in a ranking, then sorts by the combined score. This lets a strong match in both rankings rise above a match in just one.

Spans use Python’s `text[start:end]` convention. The first character is included and the last index is excluded. To print the same passage while preserving line endings:

```bash
uv run python -c 'print(open("src/hybrid.py", encoding="utf-8", newline="").read()[0:898])'
```

To ask for a short explanation with sources, run:

```bash
uv run python -m src answer "How does reciprocal rank fusion combine rankings?" --k 3
```

The first answer downloads [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B). Allow several gigabytes of disk space for the Python environment and model files. CPU generation used up to 6.6 GB of memory in an earlier batch run. Indexing and BM25 search only need the installed Python dependencies.

## Search your own repository

Point `--raw_directory` at a local checkout. The example keeps its index separate from the quick start. Replace `../my-project` with your directory.

```bash
uv run python -m src index --raw_directory ../my-project --processed_directory data/my-project
uv run python -m src search "Where are retry limits configured?" --processed_directory data/my-project --k 5
uv run python -m src answer "How are failed requests retried?" --processed_directory data/my-project
```

After editing the repository, update the same index:

```bash
uv run python -m src index --raw_directory ../my-project --processed_directory data/my-project --incremental
```

Run from the same working directory each time. SpanScout stores relative file paths. Incremental indexing still reads files to check their hashes, but reuses the chunk records for unchanged files.

| Input | How SpanScout handles it |
| --- | --- |
| Python (`.py`) | Prefers class and function boundaries, including decorators. Falls back to text boundaries if parsing fails. |
| Markdown (`.md`, `.mdx`) | Starts a new section at headings and tries to keep fenced blocks together. |
| Text (`.txt`, `.rst`) | Prefers paragraphs, then line breaks. |
| Other files | Skips unsupported extensions, symlinked files, binary content, non-UTF-8 text and files over 2,000,000 bytes. |

The scanner skips common build and environment directories. It does **not** apply your repository’s `.gitignore`. Choose the input directory deliberately, especially when a checkout contains private notes or generated text.
