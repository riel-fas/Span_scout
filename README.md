# SpanScout

**Search a Python repository, jump to the matching code, and ask questions about what you found.**

SpanScout turns source files and documentation into a local search index. Every result includes a file path and the exact character range you can open to verify it. Search works without a language model. For a written answer, SpanScout passes the highest-ranked passages to Qwen on your CPU.

[Quick start](#quick-start) · [Your own repository](#search-your-own-repository) · [HTTP API](#local-http-api) · [Benchmarks](#retrieval-benchmarks) · [Maintenance](#maintenance)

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

## How retrieval works

```mermaid
flowchart TD
    Files["Source files and docs"] --> Chunks["Split into source spans"]
    Chunks --> Terms["Term counts and paths"]
    Chunks --> Vectors["Optional MiniLM vectors"]
    Terms --> BM["BM25"]
    Vectors --> Dense["Cosine similarity"]
    Query["Question"] --> BM
    Query --> Dense
    BM --> Rank["Choose a ranking or fuse both"]
    Dense --> Rank
    Rank --> Hits["Ranked file paths and spans"]
    Hits --> Context["Read the original passages"]
    Context --> Answer["Local Qwen answer"]
```

**Chunking.** The default `--max_chunk_size 2000` is a ceiling in characters. The splitter aims for 75% of the limit, or 1,500 characters by default. Shorter passages make small definitions easier to locate. Oversized lines are split, and whitespace-only spans are discarded.

**Lexical search.** BM25 indexes words from the passage, its file path and its enclosing symbols or headings. A query for `check fresh` can match `check_fresh` because the tokenizer keeps compound identifiers and also indexes their parts. Ranking uses `k1 = 1.2` and `b = 0.75`. Ties are resolved by path and offset.

**Semantic and hybrid search.** The optional [MiniLM model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) embeds the path and passage together, truncating at 256 tokens. Semantic search compares normalized vectors. Hybrid search merges both rankings with reciprocal rank fusion.

```bash
# Using the quick-start index
uv run python -m src semantic_index
uv run python -m src search "How are search results combined?" --mode semantic
uv run python -m src search "How are search results combined?" --mode hybrid
```

Rebuild vectors after changing the index. The command reuses unchanged vectors. If you use a custom `--processed_directory`, pass it to both `semantic_index` and the search commands.

**Generation.** Qwen receives labeled snippets in ranking order, with a 3,072-token prompt budget and up to 200 new tokens. Some retrieved passages may fall outside the prompt. The model can misread a constant or invent a default value. Check the source before relying on an answer, especially for numbers, flags and configuration.

## Command reference

Run each command with `uv run python -m src`. Use `uv run python -m src search --help` for command-specific help.

| Command | Purpose | Main options |
| --- | --- | --- |
| `index` | Build or refresh an index | `--raw_directory`, `--processed_directory`, `--max_chunk_size`, `--incremental` |
| `search "query"` | Print ranked spans and save JSON | `--k 10`, `--mode bm25`, `--save_path`, `--cache` |
| `answer "query"` | Generate an answer with sources | `--k 5`, `--mode bm25`, `--model_name`, `--save_path` |
| `search_dataset` | Search a JSON question set | `--dataset_path`, `--save_directory`, `--k 10`, `--mode`, `--cache` |
| `answer_dataset` | Generate answers from saved rankings | `--results_path`, `--raw_directory`, `--save_directory`, `--model_name` |
| `evaluate` | Compare predictions with labeled source spans | `--results_path`, `--dataset_path` |
| `semantic_index` | Build or refresh the vector index | `--processed_directory` |
| `serve` | Start the local API | `--port 8000`, `--processed_directory` |

The default corpus is `data/raw/` and the default index lives in `data/processed/`. Commands that load an index accept `--processed_directory`. Single-query JSON goes to `data/output/search_results/single/search.json` or `data/output/search_results_and_answer/single/answer.json`. Use `--save_path` to keep multiple runs.

## Batch search and evaluation

To try a complete retrieval check on the quick-start index, save the following JSON as `data/example.json`. The source range is a label for evaluation. Search uses the question text.

```json
{
  "rag_questions": [
    {
      "question_id": "fusion-1",
      "question": "How does reciprocal rank fusion combine rankings?",
      "sources": [
        {
          "file_path": "src/hybrid.py",
          "first_character_index": 0,
          "last_character_index": 898
        }
      ],
      "answer": "It sums 1 / (60 + rank) across rankings for each result."
    }
  ]
}
```

For unlabeled questions, omit both `sources` and `answer`. Keep unique, stable IDs when comparing results across runs.

```bash
uv run python -m src search_dataset --dataset_path data/example.json --save_directory data/output/hits --k 5
uv run python -m src evaluate --results_path data/output/hits/example.json --dataset_path data/example.json
uv run python -m src answer_dataset --results_path data/output/hits/example.json --raw_directory src --save_directory data/output/answers
```

Batch commands keep the input filename. Choose separate output directories for datasets with identical names. `answer_dataset` reads the saved spans directly, so regenerate search results if the source files change.

## Local HTTP API

Start the server in one terminal. In another, send a request against the quick-start index.

```bash
uv run python -m src serve --port 8000
```

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"Where is the cache stored?","k":3,"mode":"bm25"}'
```

`POST /search` returns `question` and `retrieved_sources`. `POST /answer` accepts the same payload and adds `answer`. The API accepts `k` from 0 to 100 and defaults to 5. The server listens on loopback and handles one request at a time. It has no authentication. Reindex changed files before asking about them and restart the server after refreshing vectors.

## Retrieval benchmarks

On a vLLM 0.10.1 snapshot, SpanScout indexed **1,969 files** into **18,864 chunks**. The table shows BM25 retrieval on 199 labeled questions with the default chunk setting. The corpus and labels are excluded from the source archive.

| Dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Documentation | 100 | 70.0% | 88.0% | **91.0%** | 95.0% |
| Python code | 99 | 61.6% | 78.8% | **88.9%** | 91.9% |

A match requires the same file path and an intersection-over-union of at least 0.05 between the retrieved and reference spans. Each question scores the fraction of its labeled spans found in the first *k* results. The final score averages those fractions across labeled questions.

These scores measure **source retrieval**. They say nothing about the accuracy of generated answers. The questions informed tuning, so performance on unfamiliar repositories may differ.

| Retrieval mode | Docs recall@5 | Code recall@5 |
| --- | ---: | ---: |
| BM25 | 91.0% | 88.9% |
| Semantic | 71.0% | 52.5% |
| Hybrid | 89.0% | 77.8% |

BM25 remains the default because it had the best recall on both sets and needs no embedding step. In the original CPU benchmark on an Intel Core i7-9750H with 32 GB RAM and Python 3.12, indexing took 16.4 seconds and searching both sets took about 11 seconds. Generating answers took 35–41 seconds per question on average.

## Maintenance

| Command | Effect |
| --- | --- |
| `make install` | Sync dependencies with uv. |
| `make run ARGS="search 'check_fresh' --k 3"` | Run a CLI command. |
| `make debug ARGS="search 'check_fresh'"` | Run under the Python debugger. |
| `make lint` / `make lint-strict` | Run flake8 and mypy with standard or strict checks. |
| `make clean` | Remove Python bytecode directories under `src/` and the local mypy cache. Keep the corpus, indexes, outputs and environment. |
| `make archive` | Create a fresh `dist/spanscout.zip` with the project configuration, README and Python source. Requires the `zip` command. |

- **Stale index** — rerun `index --incremental` with the original directories and chunk setting.
- **Repeated searches** — enable `--cache` for the compiled BM25 index and saved rankings. Use only locally built index and cache files.
- **Offline use** — install dependencies and download the desired models first. Set `HF_HUB_OFFLINE=1` for subsequent offline runs. Set `HF_HOME` before the first download to choose a cache directory.
- **Sharing** — use `make archive` instead of compressing the working directory. Review the archive contents with `unzip -Z1 dist/spanscout.zip`.

## Project notes

The code is organized around [chunking](src/chunking.py), [indexing](src/indexer.py), [BM25 ranking](src/retrieval.py), [rank fusion](src/hybrid.py), [generation](src/generation.py) and [evaluation](src/evaluation.py). See [the CLI](src/cli.py) and [HTTP service](src/api.py) for entry points.

The original implementation, automated checks and benchmark workflow were developed with Claude Code. The public packaging and documentation were revised with ChatGPT.
