"""Pydantic models exchanged between pipeline stages."""

import uuid
from typing import Any

from pydantic import BaseModel, Field, model_validator


class MinimalSource(BaseModel):
    """A half-open character span ``[first, last)`` of a corpus file."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question without reference labels."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str

    @model_validator(mode="before")
    @classmethod
    def _keep_labels(cls, data: Any) -> Any:
        """Stop a malformed labeled record from losing its labels.

        Without this, the union in ``RagDataset`` would fall back to this
        class and silently drop ``sources`` and ``answer``.
        """
        if cls is UnansweredQuestion and isinstance(data, dict):
            if "sources" in data or "answer" in data:
                raise ValueError("record has labels: not unanswered")
        return data


class AnsweredQuestion(UnansweredQuestion):
    """A question with its reference sources and answer."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of questions."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Ranked sources retrieved for one question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Retrieved sources plus the generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Output file of a search run."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Output file of an answer run."""

    search_results: list[MinimalAnswer]
    k: int
