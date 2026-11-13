"""Validated JSON input and output."""

from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .paths import RagError, write_atomic

Model = TypeVar("Model", bound=BaseModel)


def load_model(path: str, model: type[Model]) -> Model:
    """Read a JSON file into ``model`` with a short error on failure."""
    try:
        data = Path(path).read_bytes()
        return model.model_validate_json(data)
    except OSError as error:
        raise RagError(f"cannot read {path}: {error.strerror}") from error
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise RagError(
            f"invalid {model.__name__} in {path} "
            f"({error.error_count()} error(s), first at '{where}': "
            f"{first['msg']})"
        ) from error


def output_path(input_path: str, save_directory: str) -> Path:
    """Keep the input basename inside ``save_directory``."""
    return Path(save_directory, Path(input_path).name)


def save_model(path: Path, model: BaseModel, input_path: str = "") -> None:
    """Write ``model`` as UTF-8 JSON, never over its own input."""
    if input_path and path.exists() and path.samefile(input_path):
        raise RagError(f"refusing to overwrite the input file {input_path}")
    try:
        write_atomic(path, model.model_dump_json(indent=2).encode())
    except OSError as error:
        raise RagError(f"cannot write {path}: {error.strerror}") from error
