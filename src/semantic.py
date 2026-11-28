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
