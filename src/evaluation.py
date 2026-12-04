"""Estimate retrieval recall at several ranking depths."""

from .models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)

MIN_IOU = 0.05
DEPTHS = (1, 3, 5, 10)


def iou(first: MinimalSource, second: MinimalSource) -> float:
    """Intersection over union of two spans; 0 across different files."""
    if first.file_path != second.file_path:
        return 0.0
    overlap = min(first.last_character_index, second.last_character_index)
    overlap -= max(first.first_character_index, second.first_character_index)
    if overlap <= 0:
        return 0.0
    union = (
        first.last_character_index - first.first_character_index
        + second.last_character_index - second.first_character_index
        - overlap
    )
    return overlap / union


def question_recall(
    references: list[MinimalSource], retrieved: list[MinimalSource]
) -> float:
    """Share of reference sources matched by any retrieved source."""
    found = sum(
        any(iou(reference, result) >= MIN_IOU for result in retrieved)
        for reference in references
    )
    return found / len(references)
