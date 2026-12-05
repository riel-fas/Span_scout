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


def evaluate(results: StudentSearchResults, dataset: RagDataset) -> list[str]:
    """Average per-question recall over labeled questions, as report lines.

    A labeled question absent from the results scores 0. Questions without
    reference sources are excluded. The first record of a duplicated id wins.
    """
    predictions: dict[str, list[MinimalSource]] = {}
    duplicates = 0
    for result in results.search_results:
        duplicates += result.question_id in predictions
        predictions.setdefault(result.question_id, result.retrieved_sources)
    labeled: dict[str, list[MinimalSource]] = {}
    empty = 0
    repeated = 0
    for question in dataset.rag_questions:
        if isinstance(question, AnsweredQuestion) and question.sources:
            repeated += question.question_id in labeled
            labeled.setdefault(question.question_id, question.sources)
        else:
            empty += 1
    missing = [key for key in labeled if key not in predictions]
    lines = [
        "Retrieval recall (local estimate)",
        f"labeled questions: {len(labeled)}; without labels: {empty}; "
        f"missing predictions: {len(missing)}; duplicate predictions: "
        f"{duplicates}; duplicate dataset ids: {repeated}",
    ]
    if missing:
        lines.append(f"missing ids: {', '.join(missing)}")
    if not labeled:
        return lines + ["no labeled question: recall is undefined"]
    for depth in DEPTHS:
        if depth <= results.k:
            scores = [
                question_recall(sources, predictions.get(key, [])[:depth])
                for key, sources in labeled.items()
            ]
            lines.append(f"Recall@{depth}: {sum(scores) / len(scores):.3f}")
    if results.k not in DEPTHS and results.k > 0:
        scores = [
            question_recall(sources, predictions.get(key, [])[:results.k])
            for key, sources in labeled.items()
        ]
        lines.append(f"Recall@{results.k}: {sum(scores) / len(scores):.3f}")
    return lines
