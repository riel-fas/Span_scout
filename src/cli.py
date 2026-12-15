"""Command-line interface (Python Fire)."""

import hashlib
import importlib
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from tqdm import tqdm

from .api import HOST, make_server
from .chunking import MAX_CHUNK_SIZE
from .datasets import load_model, output_path, save_model
from .evaluation import evaluate
from .generation import MODEL_NAME, Generator, read_snippets
from .hybrid import Searcher
from .incremental import update_index
from .indexer import build_index, read_index_bytes
from .models import (
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)
from .paths import (
    ANSWER_DIRECTORY,
    PROCESSED_DIRECTORY,
    RAW_DIRECTORY,
    SEARCH_DIRECTORY,
    RagError,
)
from .retrieval import load_index
from .semantic import build_vectors

fire: Any = importlib.import_module("fire")
Command = TypeVar("Command", bound=Callable[..., None])


def as_text(*names: str) -> Callable[[Command], Command]:
    """Keep these options as typed: Fire would turn "123" into an int."""

    def decorate(function: Command) -> Command:
        """Attach Fire's parser metadata to ``function``."""
        fire.decorators.SetParseFn(str, *names)(function)
        return function

    return decorate


def _check_int(name: str, value: object, low: int, high: int) -> int:
    """Validate a numeric option."""
    if type(value) is not int or not low <= value <= high:
        raise RagError(f"--{name} must be an integer in {low}..{high}")
    return value


def _check_flag(name: str, value: object) -> bool:
    """Accept a flag, including ``--name false`` which Fire keeps as text."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    raise RagError(f"--{name} must be true or false")


def _check_k(k: object) -> int:
    """Validate ``k``; 0 is allowed and returns nothing."""
    return _check_int("k", k, 0, 1_000_000)


def _results_path(current: str, legacy: str) -> str:
    """Resolve the results flag while supporting existing scripts."""
    if current and legacy and current != legacy:
        raise RagError("conflicting results paths")
    if not (current or legacy):
        raise RagError("provide --results_path")
    return current or legacy


def _show(sources: list[MinimalSource]) -> None:
    """Print ranked sources."""
    if not sources:
        print("No matching source.")
    for source in sources:
        print(
            f"{source.file_path} [{source.first_character_index}:"
            f"{source.last_character_index}]"
        )


class Cli:
    """SpanScout can index, search and answer questions about code."""

    @as_text("raw_directory", "processed_directory")
    def index(
        self,
        max_chunk_size: int = MAX_CHUNK_SIZE,
        raw_directory: str = RAW_DIRECTORY,
        processed_directory: str = PROCESSED_DIRECTORY,
        incremental: bool = False,
    ) -> None:
        """Chunk the corpus and save the index."""
        size = _check_int("max_chunk_size", max_chunk_size, 1, MAX_CHUNK_SIZE)
        incremental = _check_flag("incremental", incremental)
        build = update_index if incremental else build_index
        _, report = build(raw_directory, processed_directory, size)
        if incremental:
            print(
                "files added: {added}, changed: {changed}, removed: "
                "{removed}, unchanged: {unchanged}".format(**report)
            )
        print(
            f"Ingestion complete! Indexed {report['chunks']} chunks from "
            f"{report['files']} files under {processed_directory}/"
        )

    @as_text("query", "processed_directory", "save_path", "mode")
    def search(
        self,
        query: str,
        k: int = 10,
        processed_directory: str = PROCESSED_DIRECTORY,
        save_path: str = f"{SEARCH_DIRECTORY}/single/search.json",
        mode: str = "bm25",
        cache: bool = False,
    ) -> None:
        """Print and save the top-k sources of one query."""
        _check_k(k)
        cache = _check_flag("cache", cache)
        searcher = Searcher(processed_directory, mode, cache)
        question = UnansweredQuestion(question=query)
        sources = searcher.search(query, k)
        searcher.close()
        result = MinimalSearchResults(
            question_id=question.question_id,
            question=query,
            retrieved_sources=sources,
        )
        save_model(
            Path(save_path),
            StudentSearchResults(search_results=[result], k=k),
        )
        _show(sources)
        print(f"Saved search results to {save_path}", file=sys.stderr)

    @as_text("dataset_path", "save_directory", "processed_directory",
             "mode")
    def search_dataset(
        self,
        dataset_path: str,
        save_directory: str = f"{SEARCH_DIRECTORY}/UnansweredQuestions",
        k: int = 10,
        processed_directory: str = PROCESSED_DIRECTORY,
        mode: str = "bm25",
        cache: bool = False,
    ) -> None:
        """Search every question of a dataset."""
        _check_k(k)
        cache = _check_flag("cache", cache)
        dataset = load_model(dataset_path, RagDataset)
        searcher = Searcher(processed_directory, mode, cache)
        results = [
            MinimalSearchResults(
                question_id=item.question_id,
                question=item.question,
                retrieved_sources=searcher.search(item.question, k),
            )
            for item in tqdm(dataset.rag_questions, desc="Searching")
        ]
        searcher.close()
        target = output_path(dataset_path, save_directory)
        save_model(
            target,
            StudentSearchResults(search_results=results, k=k),
            dataset_path,
        )
        if searcher.cache:
            print(
                f"query cache: {searcher.cache.hits} hits, "
                f"{searcher.cache.misses} misses",
                file=sys.stderr,
            )
        print(f"Saved search results to {target}")

    @as_text("query", "processed_directory", "save_path", "mode",
             "model_name")
    def answer(
        self,
        query: str,
        k: int = 5,
        processed_directory: str = PROCESSED_DIRECTORY,
        save_path: str = f"{ANSWER_DIRECTORY}/single/answer.json",
        mode: str = "bm25",
        model_name: str = MODEL_NAME,
    ) -> None:
        """Retrieve context and answer one query."""
        _check_k(k)
        searcher = Searcher(processed_directory, mode)
        question = UnansweredQuestion(question=query)
        sources = searcher.search(query, k)
        snippets = read_snippets(sources, searcher.bm25.raw_directory)
        text = Generator(model_name).answer(query, snippets)
        result = MinimalAnswer(
            question_id=question.question_id,
            question=query,
            retrieved_sources=sources,
            answer=text,
        )
        save_model(
            Path(save_path),
            StudentSearchResultsAndAnswer(search_results=[result], k=k),
        )
        print(text)
        print("\nSources:")
        _show(sources)
        print(f"Saved answer to {save_path}", file=sys.stderr)

    @as_text("results_path", "save_directory", "raw_directory",
             "model_name", "student_search_results_path")
    def answer_dataset(
        self,
        results_path: str = "",
        save_directory: str = f"{ANSWER_DIRECTORY}/UnansweredQuestions",
        raw_directory: str = RAW_DIRECTORY,
        model_name: str = MODEL_NAME,
        *,
        student_search_results_path: str = "",
    ) -> None:
        """Answer saved search results without retrieving again."""
        path = _results_path(results_path, student_search_results_path)
        found = load_model(path, StudentSearchResults)
        # Validate every source before paying for the model.
        contexts = [
            read_snippets(item.retrieved_sources, raw_directory)
            for item in found.search_results
        ]
        print(f"Loaded {len(contexts)} questions", file=sys.stderr)
        generator = Generator(model_name)
        answers = [
            MinimalAnswer(
                **item.model_dump(),
                answer=generator.answer(item.question, snippets),
            )
            for item, snippets in zip(
                tqdm(found.search_results, desc="Answering"), contexts
            )
        ]
        target = output_path(path, save_directory)
        save_model(
            target,
            StudentSearchResultsAndAnswer(search_results=answers, k=found.k),
            path,
        )
        print(f"Saved answers to {target}")

    @as_text("results_path", "dataset_path", "student_search_results_path")
    def evaluate(
        self,
        results_path: str = "",
        dataset_path: str = "",
        *,
        student_search_results_path: str = "",
    ) -> None:
        """Estimate recall@k against a labeled dataset."""
        path = _results_path(results_path, student_search_results_path)
        if not dataset_path:
            raise RagError("provide --dataset_path")
        results = load_model(path, StudentSearchResults)
        dataset = load_model(dataset_path, RagDataset)
        print("\n".join(evaluate(results, dataset)))

    @as_text("processed_directory")
    def semantic_index(
        self, processed_directory: str = PROCESSED_DIRECTORY
    ) -> None:
        """Embed every indexed chunk."""
        index, data = load_index(processed_directory)
        fingerprint = hashlib.sha256(data).hexdigest()
        total, new = build_vectors(index, processed_directory, fingerprint)
        print(
            f"Vectors for {total} chunks under {processed_directory}/ "
            f"({new} embedded, {total - new} reused)"
        )

    @as_text("processed_directory")
    def serve(
        self,
        port: int = 8000,
        processed_directory: str = PROCESSED_DIRECTORY,
    ) -> None:
        """Serve /search and /answer on 127.0.0.1."""
        _check_int("port", port, 0, 65535)
        read_index_bytes(processed_directory)
        with make_server(processed_directory, port) as server:
            print(
                f"Serving on http://{HOST}:{server.server_port}", flush=True
            )
            server.serve_forever()


def main() -> None:
    """Run the CLI, turning failures into one-line messages."""
    try:
        fire.Fire(Cli, name="python -m src")
    except (RagError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
    except MemoryError:
        print("error: out of memory", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)
    except Exception as error:  # Last resort: never show a traceback.
        print(
            f"error: unexpected {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        sys.exit(1)
