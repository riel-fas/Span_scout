"""Dense retrieval with a small CPU sentence-embedding model."""

import hashlib
import importlib
import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from .indexer import Index
from .paths import RagError, read_text, write_atomic

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_FILE = "vectors.npz"
BATCH = 8


class Embedder:
    """Mean-pooled, L2-normalised MiniLM embeddings."""

    def __init__(self) -> None:
        """Load the model (downloaded the first time)."""
        self._torch: Any = importlib.import_module("torch")
        transformers: Any = importlib.import_module("transformers")
        try:
            self._tokenizer: Any = transformers.AutoTokenizer.from_pretrained(
                EMBEDDING_MODEL
            )
            self._model: Any = transformers.AutoModel.from_pretrained(
                EMBEDDING_MODEL
            )
        except (OSError, ValueError) as error:
            raise RagError(
                f"cannot load {EMBEDDING_MODEL}; check the network or HF_HOME"
            ) from error
        self._model.eval()

    def embed(self, texts: list[str]) -> NDArray[np.float32]:
        """Return one unit vector per text."""
        batch = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        with self._torch.inference_mode():
            hidden = self._model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        pooled = self._torch.nn.functional.normalize(pooled, dim=1)
        return np.asarray(pooled.numpy(), dtype=np.float32)


def _chunk_texts(index: Index) -> list[str]:
    """Return chunk texts in the same order as the BM25 chunk ids."""
    texts = []
    for path in sorted(index.files):
        record = index.files[path]
        if record.chunks:
            content = read_text(Path(path))
            for chunk in record.chunks:
                texts.append(f"{path}\n{content[chunk.start:chunk.end]}")
    return texts


def _stored_vectors(path: Path) -> dict[str, NDArray[np.float32]]:
    """Return previous vectors by chunk-text hash, if the file is usable."""
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["model"]) != EMBEDDING_MODEL:
                return {}
            return dict(zip(data["keys"].tolist(), data["vectors"]))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return {}


def build_vectors(
    index: Index, processed_directory: str, fingerprint: str
) -> tuple[int, int]:
    """Embed new chunk texts; return the total and the number embedded.

    Texts are batched by length so that little time is spent on padding,
    and a chunk whose text did not change keeps its previous vector.
    """
    texts = _chunk_texts(index)
    keys = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
    path = Path(processed_directory, VECTOR_FILE)
    known = _stored_vectors(path)
    todo = sorted(
        (i for i, key in enumerate(keys) if key not in known),
        key=lambda i: len(texts[i]),
    )
    if todo:
        embedder = Embedder()
        for start in tqdm(range(0, len(todo), BATCH), desc="Embedding"):
            batch = todo[start:start + BATCH]
            vectors = embedder.embed([texts[i] for i in batch])
            known.update(zip((keys[i] for i in batch), vectors))
    buffer = io.BytesIO()
    np.savez(
        buffer,
        vectors=np.stack([known[key] for key in keys]),
        keys=np.array(keys),
        fingerprint=np.array(fingerprint),
        model=np.array(EMBEDDING_MODEL),
    )
    write_atomic(path, buffer.getvalue())
    return len(texts), len(todo)


class SemanticIndex:
    """Cosine ranking over the persisted vectors."""

    def __init__(self, processed_directory: str, fingerprint: str) -> None:
        """Load vectors and refuse those of another index."""
        path = Path(processed_directory, VECTOR_FILE)
        try:
            with np.load(path, allow_pickle=False) as data:
                stored = str(data["fingerprint"])
                self.vectors = data["vectors"]
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            raise RagError(
                f"no usable vectors at {path}: run the semantic_index command"
            ) from error
        if stored != fingerprint:
            raise RagError("stale vectors: run the semantic_index command")
        self.embedder = Embedder()

    def rank(self, query: str, k: int) -> list[int]:
        """Return the ids of the ``k`` closest chunks, ties by id."""
        if not query.strip() or k <= 0:
            return []
        scores = self.vectors @ self.embedder.embed([query])[0]
        order = np.argsort(-scores, kind="stable")[:k]
        return [int(number) for number in order]
